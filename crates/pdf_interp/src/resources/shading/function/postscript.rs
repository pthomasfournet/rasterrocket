//! Type 4 (PostScript calculator) functions, PDF §7.10.5.
//!
//! A program is parsed once into a flat table of procedures
//! ([`Program::parse`]) and run any number of times ([`Program::run`]).
//! The interpreter implements the operator set of §7.10.5 — arithmetic,
//! relational, boolean and bitwise, stack, and the `if`/`ifelse`
//! conditionals.  The language has no loops, definitions, strings or
//! arrays, so a run executes each token of the program at most once.
//! Parsing, costing and running keep the nesting of procedures on heap
//! stacks, never in native recursion, so the depth of nesting is bounded
//! only by the token count ([`MAX_PS_TOKENS`]).  A token
//! does not do bounded work, though: `n copy` pushes `n` entries and
//! `n j roll` moves `n`, with `n` up to the depth of the operand stack,
//! itself bounded by [`MAX_PS_STACK`].  A run therefore carries fuel: each
//! token charges one unit and `copy` and `roll` one more per entry they
//! push or move, and a run that exhausts [`MAX_PS_FUEL`] is abandoned.
//! [`Program::cost`] bounds the fuel one run can spend.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

/// A parsed Type 4 program.
#[derive(Debug)]
pub(super) struct Program {
    /// Every procedure of the program, each after the procedures it holds:
    /// a conditional's procedures precede the procedure of the conditional,
    /// and the outermost `{ }` block is the last.
    procs: Vec<Vec<PsTok>>,
    /// Set by the first run that exhausts [`MAX_PS_FUEL`], which logs it.
    exhausted: AtomicBool,
}

impl Program {
    /// Bytes the program holds on the heap: its procedures.
    pub(super) fn heap_bytes(&self) -> usize {
        self.procs
            .iter()
            .map(|p| size_of::<Vec<PsTok>>() + size_of_val(p.as_slice()))
            .sum()
    }

    /// Parse the program text `src`, a single `{ }` block.
    ///
    /// # Errors
    ///
    /// A [`ParseError`] naming the first construct that is not a valid
    /// calculator program, or the limit the program exceeds.
    pub(super) fn parse(src: &[u8]) -> Result<Self, ParseError> {
        let lexemes = ps_lex(src);
        if lexemes.len() > MAX_PS_TOKENS {
            return Err(ParseError::TooLong(lexemes.len()));
        }
        let body = match lexemes.split_first() {
            Some((&first, body)) if first == b"{" => body,
            _ => return Err(ParseError::NoProcedure),
        };
        let procs = parse_procs(body)?;
        Ok(Self {
            procs,
            exhausted: AtomicBool::new(false),
        })
    }

    /// A bound on the fuel one run spends, at most [`MAX_PS_FUEL`]: every
    /// token, both branches of each conditional included, counted once,
    /// and for each `copy` and `roll` the count it takes.  A count pushed
    /// by the literal before the operator is read from the program; any
    /// other is bounded by [`MAX_PS_STACK`].
    pub(super) fn cost(&self) -> u64 {
        // A procedure follows the procedures it holds, so their costs are
        // known when it is reached.
        let mut costs: Vec<u64> = Vec::with_capacity(self.procs.len());
        for toks in &self.procs {
            let cost = toks
                .iter()
                .enumerate()
                .map(|(i, t)| match *t {
                    PsTok::Num(_) | PsTok::Op(_) => 1 + literal_work(toks, i),
                    PsTok::If(then) => costs[then].saturating_add(1),
                    PsTok::IfElse(then, other) => {
                        costs[then].saturating_add(costs[other]).saturating_add(1)
                    }
                })
                .fold(0, u64::saturating_add);
            costs.push(cost);
        }
        costs.last().copied().unwrap_or(0).min(MAX_PS_FUEL)
    }

    /// Run the program on `inputs` (already clipped to `Domain`) and return
    /// the top `n` stack values, deepest first.  `None` on any execution
    /// error, on a run that exhausts [`MAX_PS_FUEL`] (logged once per
    /// program), on fewer than `n` results, or on a boolean result.
    pub(super) fn run(&self, inputs: impl IntoIterator<Item = f64>, n: usize) -> Option<Vec<f64>> {
        let inputs = inputs.into_iter();
        let run = |Scratch { stack, frames }: &mut Scratch| {
            stack.clear();
            stack.extend(inputs.map(PsVal::Num));
            let mut fuel = MAX_PS_FUEL;
            match exec(&self.procs, stack, frames, &mut fuel) {
                Ok(()) => {}
                Err(Halt::Error) => return None,
                Err(Halt::OutOfFuel) => {
                    if !self.exhausted.swap(true, Ordering::Relaxed) {
                        log::warn!(
                            "function: Type 4 program exceeds the work limit of {MAX_PS_FUEL} \
                             stack operations per evaluation — evaluation abandoned"
                        );
                    }
                    return None;
                }
            }
            let first = stack.len().checked_sub(n)?;
            stack[first..]
                .iter()
                .map(|v| match *v {
                    PsVal::Num(x) => Some(x),
                    PsVal::Bool(_) => None,
                })
                .collect()
        };
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut scratch) => {
                let out = run(&mut scratch);
                if scratch.stack.capacity() > KEPT_STACK {
                    scratch.stack.clear();
                    scratch.stack.shrink_to(KEPT_STACK);
                }
                if scratch.frames.capacity() > KEPT_STACK {
                    scratch.frames.clear();
                    scratch.frames.shrink_to(KEPT_STACK);
                }
                out
            }
            Err(_) => run(&mut Scratch::default()),
        })
    }
}

/// Operand-stack entries, and procedure frames, a thread keeps allocated
/// between runs.
const KEPT_STACK: usize = 1 << 10;

/// The working storage of a run.
#[derive(Default)]
struct Scratch {
    /// The operand stack.
    stack: Vec<PsVal>,
    /// The procedures a run has entered and not finished, outermost first,
    /// each as its index in [`Program::procs`] and the position of its
    /// token after the conditional that entered the next.
    frames: Vec<(usize, usize)>,
}

thread_local! {
    /// The working storage of the runs on this thread, reused so that a
    /// run allocates only its result.
    static SCRATCH: std::cell::RefCell<Scratch> = const {
        std::cell::RefCell::new(Scratch { stack: Vec::new(), frames: Vec::new() })
    };
}

/// Why a Type 4 program failed to parse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ParseError {
    /// The program does not open with `{`.
    NoProcedure,
    /// A `{` has no matching `}`.
    Unbalanced,
    /// Tokens follow the `}` that closes the program.
    TrailingTokens,
    /// A word that is neither a number nor a calculator operator.
    UnknownWord(String),
    /// A numeric literal outside the range of a real number.
    NumberOutOfRange(String),
    /// A procedure that is not an operand of `if` or `ifelse`, or an `if` or
    /// `ifelse` without its procedure operands.
    MisplacedProcedure,
    /// More than [`MAX_PS_TOKENS`] tokens.
    TooLong(usize),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoProcedure => f.write_str("the program does not open with `{`"),
            Self::Unbalanced => f.write_str("a `{` has no matching `}`"),
            Self::TrailingTokens => f.write_str("tokens follow the closing `}` of the program"),
            Self::UnknownWord(w) => write!(f, "`{w}` is not a calculator operator"),
            Self::NumberOutOfRange(w) => write!(f, "the number `{w}` is out of range"),
            Self::MisplacedProcedure => {
                f.write_str("a procedure is not the operand of `if` or `ifelse`")
            }
            Self::TooLong(n) => write!(f, "{n} tokens exceed the limit of {MAX_PS_TOKENS}"),
        }
    }
}

/// Upper bound on the tokens of a program; tint transforms and shading
/// functions run to tens or hundreds of tokens.
pub(super) const MAX_PS_TOKENS: usize = 100_000;

/// Upper bound on the fuel of one run (see the module documentation): ten
/// times the most tokens a program holds.
pub(super) const MAX_PS_FUEL: u64 = 1 << 20;

/// Upper bound on the operand stack.  `copy` pushes up to the current depth
/// for one token, so the token bound alone does not bound the stack.
pub(super) const MAX_PS_STACK: usize = 100_000;

/// A value on the operand stack.  Booleans arise from the relational and
/// boolean operators (§7.10.5).
#[derive(Clone, Copy, Debug)]
enum PsVal {
    Num(f64),
    Bool(bool),
}

/// A parsed token: a literal, an operator, or a conditional with its
/// procedure operands, each an index into [`Program::procs`].
#[derive(Debug, Clone, Copy)]
enum PsTok {
    Num(f64),
    Op(PsOp),
    If(usize),
    IfElse(usize, usize),
}

#[derive(Clone, Copy, Debug)]
enum PsOp {
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    And,
    Or,
    Xor,
    Not,
    Bitshift,
    True,
    False,
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
}

/// The operator named `word`; `if` and `ifelse` are resolved by the parser.
const fn parse_op(word: &[u8]) -> Option<PsOp> {
    Some(match word {
        b"abs" => PsOp::Abs,
        b"add" => PsOp::Add,
        b"atan" => PsOp::Atan,
        b"ceiling" => PsOp::Ceiling,
        b"cos" => PsOp::Cos,
        b"cvi" => PsOp::Cvi,
        b"cvr" => PsOp::Cvr,
        b"div" => PsOp::Div,
        b"exp" => PsOp::Exp,
        b"floor" => PsOp::Floor,
        b"idiv" => PsOp::Idiv,
        b"ln" => PsOp::Ln,
        b"log" => PsOp::Log,
        b"mod" => PsOp::Mod,
        b"mul" => PsOp::Mul,
        b"neg" => PsOp::Neg,
        b"round" => PsOp::Round,
        b"sin" => PsOp::Sin,
        b"sqrt" => PsOp::Sqrt,
        b"sub" => PsOp::Sub,
        b"truncate" => PsOp::Truncate,
        b"eq" => PsOp::Eq,
        b"ne" => PsOp::Ne,
        b"gt" => PsOp::Gt,
        b"ge" => PsOp::Ge,
        b"lt" => PsOp::Lt,
        b"le" => PsOp::Le,
        b"and" => PsOp::And,
        b"or" => PsOp::Or,
        b"xor" => PsOp::Xor,
        b"not" => PsOp::Not,
        b"bitshift" => PsOp::Bitshift,
        b"true" => PsOp::True,
        b"false" => PsOp::False,
        b"copy" => PsOp::Copy,
        b"dup" => PsOp::Dup,
        b"exch" => PsOp::Exch,
        b"index" => PsOp::Index,
        b"pop" => PsOp::Pop,
        b"roll" => PsOp::Roll,
        _ => return None,
    })
}

/// PDF white-space characters (ISO 32000-2 Table 1).
const fn is_white(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

/// Split the program text into words, with `{` and `}` as words of their
/// own.  A `%` comment runs to the end of its line and separates words.
fn ps_lex(src: &[u8]) -> Vec<&[u8]> {
    let ends_word = |c: &u8| is_white(*c) || matches!(c, b'{' | b'}' | b'%');
    let mut out = Vec::new();
    let mut rest = src;
    while let Some((&b, tail)) = rest.split_first() {
        rest = match b {
            b'{' | b'}' => {
                out.push(&rest[..1]);
                tail
            }
            b'%' => {
                let eol = tail.iter().position(|c| matches!(c, b'\n' | b'\r'));
                &tail[eol.unwrap_or(tail.len())..]
            }
            _ if is_white(b) => tail,
            _ => {
                let end = rest.iter().position(ends_word).unwrap_or(rest.len());
                let (word, after) = rest.split_at(end);
                out.push(word);
                after
            }
        };
    }
    out
}

/// A procedure being parsed: its tokens, and the procedures read in it but
/// not yet consumed by `if` / `ifelse`, as indices into the finished ones.
#[derive(Default)]
struct OpenProc {
    toks: Vec<PsTok>,
    operands: Vec<usize>,
}

/// Parse the words after the `{` that opens a program, which must end at
/// its matching `}`; returns the procedures in the order they close, the
/// outermost last (see [`Program::procs`]).  The procedures open at a word
/// are kept on a heap stack, so nesting costs no native stack.
fn parse_procs(words: &[&[u8]]) -> Result<Vec<Vec<PsTok>>, ParseError> {
    let mut done: Vec<Vec<PsTok>> = Vec::new();
    let mut open = vec![OpenProc::default()];
    let mut rest = words;
    while let Some(cur) = open.last_mut() {
        let Some((&word, tail)) = rest.split_first() else {
            return Err(ParseError::Unbalanced);
        };
        rest = tail;
        match word {
            b"}" => {
                let closed = open.pop().unwrap_or_default();
                if !closed.operands.is_empty() {
                    return Err(ParseError::MisplacedProcedure);
                }
                if let Some(parent) = open.last_mut() {
                    parent.operands.push(done.len());
                }
                done.push(closed.toks);
            }
            b"{" => {
                if cur.operands.len() == 2 {
                    return Err(ParseError::MisplacedProcedure);
                }
                open.push(OpenProc::default());
            }
            b"if" => {
                let [then] = <[_; 1]>::try_from(std::mem::take(&mut cur.operands))
                    .map_err(|_| ParseError::MisplacedProcedure)?;
                cur.toks.push(PsTok::If(then));
            }
            b"ifelse" => {
                let [then, otherwise] = <[_; 2]>::try_from(std::mem::take(&mut cur.operands))
                    .map_err(|_| ParseError::MisplacedProcedure)?;
                cur.toks.push(PsTok::IfElse(then, otherwise));
            }
            _ => {
                if !cur.operands.is_empty() {
                    return Err(ParseError::MisplacedProcedure);
                }
                cur.toks.push(parse_word(word)?);
            }
        }
    }
    if !rest.is_empty() {
        return Err(ParseError::TrailingTokens);
    }
    Ok(done)
}

/// A number or operator token.
fn parse_word(word: &[u8]) -> Result<PsTok, ParseError> {
    let text = || String::from_utf8_lossy(word).into_owned();
    if let Some(op) = parse_op(word) {
        return Ok(PsTok::Op(op));
    }
    match parse_number(word) {
        Some(n) if n.is_finite() => Ok(PsTok::Num(n)),
        Some(_) => Err(ParseError::NumberOutOfRange(text())),
        None => Err(ParseError::UnknownWord(text())),
    }
}

/// A PostScript number: an integer, a real with optional exponent, or a
/// radix integer `base#digits` (base 2–36, read as a 32-bit two's-complement
/// value).  `None` when `word` is not a number.
fn parse_number(word: &[u8]) -> Option<f64> {
    let text = std::str::from_utf8(word).ok()?;
    if let Some((base, digits)) = text.split_once('#') {
        let base = base.parse::<u32>().ok().filter(|b| (2..=36).contains(b))?;
        if digits.starts_with(['+', '-']) {
            return None;
        }
        let value = u32::from_str_radix(digits, base).ok()?;
        return Some(f64::from(value.cast_signed()));
    }
    // `f64::from_str` also accepts `inf` and `nan`, which are names in
    // PostScript, not numbers.
    if !text
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'))
    {
        return None;
    }
    text.parse().ok()
}

fn pop(stack: &mut Vec<PsVal>) -> Option<PsVal> {
    stack.pop()
}

fn pop_num(stack: &mut Vec<PsVal>) -> Option<f64> {
    match stack.pop()? {
        PsVal::Num(n) => Some(n),
        PsVal::Bool(_) => None,
    }
}

fn pop_bool(stack: &mut Vec<PsVal>) -> Option<bool> {
    match stack.pop()? {
        PsVal::Bool(b) => Some(b),
        PsVal::Num(_) => None,
    }
}

/// Push a number result; a non-finite one (`1 0 div`, `-1 sqrt`, an `exp`
/// overflow) is the `undefinedresult` error of §7.10.5.
fn push_num(stack: &mut Vec<PsVal>, r: f64) -> Option<()> {
    r.is_finite().then(|| stack.push(PsVal::Num(r)))
}

/// Why a run stopped before the end of the program.
enum Halt {
    /// An execution error of §7.10.5: a type error, a stack underflow or
    /// overflow, an undefined result.
    Error,
    /// The run spent its fuel.
    OutOfFuel,
}

/// Execute the outermost procedure of `procs` (see [`Program::procs`]) on
/// `stack`, spending `fuel` (see the module documentation).  A conditional
/// enters its procedure by pushing the place to resume on `frames`, a heap
/// stack, rather than by native recursion; a conditional that ends its
/// procedure pushes nothing, so a chain of conditionals each nested in the
/// last branch of the one before runs in no frames at all.
fn exec(
    procs: &[Vec<PsTok>],
    stack: &mut Vec<PsVal>,
    frames: &mut Vec<(usize, usize)>,
    fuel: &mut u64,
) -> Result<(), Halt> {
    frames.clear();
    let Some(mut proc) = procs.len().checked_sub(1) else {
        return Ok(());
    };
    let mut pc = 0;
    loop {
        let Some(&tok) = procs[proc].get(pc) else {
            match frames.pop() {
                Some(resume) => {
                    (proc, pc) = resume;
                    continue;
                }
                None => return Ok(()),
            }
        };
        pc += 1;
        let work = match tok {
            PsTok::Op(op) => 1 + op_work(op, stack),
            _ => 1,
        };
        *fuel = fuel.checked_sub(work).ok_or(Halt::OutOfFuel)?;
        let enter = match tok {
            PsTok::Num(n) => {
                stack.push(PsVal::Num(n));
                None
            }
            PsTok::Op(op) => {
                run_op(op, stack).ok_or(Halt::Error)?;
                None
            }
            PsTok::If(then) => pop_bool(stack).ok_or(Halt::Error)?.then_some(then),
            PsTok::IfElse(then, otherwise) => Some(if pop_bool(stack).ok_or(Halt::Error)? {
                then
            } else {
                otherwise
            }),
        };
        if let Some(next) = enter {
            if pc < procs[proc].len() {
                frames.push((proc, pc));
            }
            (proc, pc) = (next, 0);
        }
        if stack.len() > MAX_PS_STACK {
            return Err(Halt::Error);
        }
    }
}

/// The stack position, counted from the top, of the count operand of a
/// `copy` or `roll`, the operators whose work grows with their operand.
const fn count_operand(op: PsOp) -> Option<usize> {
    match op {
        PsOp::Copy => Some(0),
        PsOp::Roll => Some(1),
        _ => None,
    }
}

/// The entries `op` pushes or moves on `stack` beyond its own token: the
/// count of a `copy` or `roll`, bounded by the entries below it; 0 for
/// every other operator and for an operand the operator rejects.
fn op_work(op: PsOp, stack: &[PsVal]) -> u64 {
    let Some(depth) = count_operand(op) else {
        return 0;
    };
    let below = stack.len().saturating_sub(depth + 1);
    let count = match stack.len().checked_sub(depth + 1).map(|i| stack[i]) {
        Some(PsVal::Num(n)) => to_count(n).unwrap_or(0),
        _ => 0,
    };
    count.min(below) as u64
}

/// The work [`op_work`] charges for the operator at `toks[i]`, bounded
/// from the program text: a count pushed by a literal is that literal, any
/// other count at most [`MAX_PS_STACK`]; 0 for a token that is not `copy`
/// or `roll`.  A `roll` reads its count below one other operand, so the
/// literal is the second token back when the first is a literal too.
fn literal_work(toks: &[PsTok], i: usize) -> u64 {
    let Some(PsTok::Op(op)) = toks.get(i) else {
        return 0;
    };
    let Some(depth) = count_operand(*op) else {
        return 0;
    };
    let literal = i
        .checked_sub(depth + 1)
        .filter(|&j| toks[j..i].iter().all(|t| matches!(t, PsTok::Num(_))))
        .and_then(|j| match toks[j] {
            PsTok::Num(n) => to_count(n),
            _ => None,
        });
    literal.unwrap_or(MAX_PS_STACK).min(MAX_PS_STACK) as u64
}

/// Execute one operator.
fn run_op(op: PsOp, stack: &mut Vec<PsVal>) -> Option<()> {
    match op {
        PsOp::Abs => unary(stack, f64::abs),
        PsOp::Neg => unary(stack, |a| -a),
        PsOp::Ceiling => unary(stack, f64::ceil),
        PsOp::Floor => unary(stack, f64::floor),
        PsOp::Round => unary(stack, round_half_up),
        // The stack holds reals only, so `cvi` truncates like `truncate`
        // and `cvr` leaves its operand unchanged.
        PsOp::Truncate | PsOp::Cvi => unary(stack, f64::trunc),
        PsOp::Cvr => unary(stack, |a| a),
        PsOp::Sqrt => unary(stack, f64::sqrt),
        PsOp::Sin => unary(stack, |a| a.to_radians().sin()),
        PsOp::Cos => unary(stack, |a| a.to_radians().cos()),
        PsOp::Ln => unary(stack, f64::ln),
        PsOp::Log => unary(stack, f64::log10),
        PsOp::Add => binary(stack, |a, b| a + b),
        PsOp::Sub => binary(stack, |a, b| a - b),
        PsOp::Mul => binary(stack, |a, b| a * b),
        PsOp::Div => binary(stack, |a, b| a / b),
        PsOp::Exp => binary(stack, f64::powf),
        // `num den atan`: the angle in degrees, in [0, 360).
        PsOp::Atan => binary(stack, |num, den| {
            let deg = num.atan2(den).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }),
        PsOp::Idiv => int_binary(stack, |a, b| (a / b).trunc()),
        PsOp::Mod => int_binary(stack, |a, b| a % b),
        PsOp::Eq => equality(stack, true),
        PsOp::Ne => equality(stack, false),
        PsOp::Gt => compare(stack, std::cmp::Ordering::is_gt),
        PsOp::Ge => compare(stack, std::cmp::Ordering::is_ge),
        PsOp::Lt => compare(stack, std::cmp::Ordering::is_lt),
        PsOp::Le => compare(stack, std::cmp::Ordering::is_le),
        PsOp::And => logic(stack, |a, b| a & b, |a, b| a & b),
        PsOp::Or => logic(stack, |a, b| a | b, |a, b| a | b),
        PsOp::Xor => logic(stack, |a, b| a ^ b, |a, b| a ^ b),
        PsOp::Not => not(stack),
        PsOp::Bitshift => bitshift(stack),
        PsOp::True => {
            stack.push(PsVal::Bool(true));
            Some(())
        }
        PsOp::False => {
            stack.push(PsVal::Bool(false));
            Some(())
        }
        PsOp::Pop => pop(stack).map(drop),
        PsOp::Dup => {
            let v = *stack.last()?;
            stack.push(v);
            Some(())
        }
        PsOp::Exch => {
            let len = stack.len();
            if len < 2 {
                return None;
            }
            stack.swap(len - 1, len - 2);
            Some(())
        }
        PsOp::Index => index(stack),
        PsOp::Copy => copy(stack),
        PsOp::Roll => roll(stack),
    }
}

/// PostScript `round`: the nearest integer, the greater of two equally near.
fn round_half_up(a: f64) -> f64 {
    let f = a.floor();
    if a - f >= 0.5 { f + 1.0 } else { f }
}

/// Pop one number, apply `f`, push the result.
fn unary(stack: &mut Vec<PsVal>, f: impl Fn(f64) -> f64) -> Option<()> {
    let a = pop_num(stack)?;
    push_num(stack, f(a))
}

/// Pop two numbers, apply `f`, push the result.
fn binary(stack: &mut Vec<PsVal>, f: impl Fn(f64, f64) -> f64) -> Option<()> {
    let b = pop_num(stack)?;
    let a = pop_num(stack)?;
    push_num(stack, f(a, b))
}

/// Pop two numbers, truncate both toward zero, apply `f`, push the result;
/// a zero divisor is an error.  Used by `idiv` and `mod`.
fn int_binary(stack: &mut Vec<PsVal>, f: impl Fn(f64, f64) -> f64) -> Option<()> {
    let b = pop_num(stack)?.trunc();
    let a = pop_num(stack)?.trunc();
    if b == 0.0 {
        return None;
    }
    push_num(stack, f(a, b))
}

/// `eq` (`want_eq`) or `ne`: operands of different types are unequal.
fn equality(stack: &mut Vec<PsVal>, want_eq: bool) -> Option<()> {
    let b = pop(stack)?;
    let a = pop(stack)?;
    #[expect(clippy::float_cmp, reason = "PostScript `eq` compares numbers exactly")]
    let eq = match (a, b) {
        (PsVal::Num(x), PsVal::Num(y)) => x == y,
        (PsVal::Bool(x), PsVal::Bool(y)) => x == y,
        _ => false,
    };
    stack.push(PsVal::Bool(eq == want_eq));
    Some(())
}

/// `gt`, `ge`, `lt`, `le` on two numbers.
fn compare(stack: &mut Vec<PsVal>, pred: impl Fn(std::cmp::Ordering) -> bool) -> Option<()> {
    let b = pop_num(stack)?;
    let a = pop_num(stack)?;
    stack.push(PsVal::Bool(pred(a.partial_cmp(&b)?)));
    Some(())
}

/// `and`, `or`, `xor`: logical on two booleans, bitwise on two integers.
fn logic(
    stack: &mut Vec<PsVal>,
    bf: impl Fn(bool, bool) -> bool,
    nf: impl Fn(i32, i32) -> i32,
) -> Option<()> {
    let b = pop(stack)?;
    let a = pop(stack)?;
    let r = match (a, b) {
        (PsVal::Bool(x), PsVal::Bool(y)) => PsVal::Bool(bf(x, y)),
        (PsVal::Num(x), PsVal::Num(y)) => PsVal::Num(f64::from(nf(to_i32(x)?, to_i32(y)?))),
        _ => return None,
    };
    stack.push(r);
    Some(())
}

/// `not`: logical complement of a boolean, bitwise complement of an integer.
fn not(stack: &mut Vec<PsVal>) -> Option<()> {
    let r = match pop(stack)? {
        PsVal::Bool(b) => PsVal::Bool(!b),
        PsVal::Num(n) => PsVal::Num(f64::from(!to_i32(n)?)),
    };
    stack.push(r);
    Some(())
}

/// `int shift bitshift`: shift the 32 bits of `int` left by `shift`, or
/// right by `-shift` when negative.  Bits shifted out are lost and the bits
/// shifted in are 0, so a shift of 32 or more places yields 0.
fn bitshift(stack: &mut Vec<PsVal>) -> Option<()> {
    let shift = to_i32(pop_num(stack)?)?;
    let bits = to_i32(pop_num(stack)?)?.cast_unsigned();
    let amount = shift.unsigned_abs();
    let r = if shift >= 0 {
        bits.checked_shl(amount)
    } else {
        bits.checked_shr(amount)
    };
    stack.push(PsVal::Num(f64::from(r.unwrap_or(0).cast_signed())));
    Some(())
}

/// `n index`: push a copy of the element `n` places below the top.
fn index(stack: &mut Vec<PsVal>) -> Option<()> {
    let n = to_count(pop_num(stack)?)?;
    let idx = stack.len().checked_sub(n.checked_add(1)?)?;
    stack.push(stack[idx]);
    Some(())
}

/// `n copy`: duplicate the top `n` elements, preserving their order.
fn copy(stack: &mut Vec<PsVal>) -> Option<()> {
    let n = to_count(pop_num(stack)?)?;
    let start = stack.len().checked_sub(n)?;
    stack.extend_from_within(start..);
    Some(())
}

/// `n j roll`: rotate the top `n` elements by `j` places toward the top
/// (away from it when `j` is negative).
fn roll(stack: &mut Vec<PsVal>) -> Option<()> {
    let j = to_i32(pop_num(stack)?)?;
    let n = to_count(pop_num(stack)?)?;
    if n == 0 {
        return Some(());
    }
    let start = stack.len().checked_sub(n)?;
    // The shift is `j` modulo `n`, in [0, n); a `j` in (−n, n), the usual
    // case, needs no division.  n ≤ i32::MAX.
    let n_i64 = i64::try_from(n).ok()?;
    let j = i64::from(j);
    let shift = if (0..n_i64).contains(&j) {
        j
    } else if (-n_i64..0).contains(&j) {
        j + n_i64
    } else {
        j.rem_euclid(n_i64)
    };
    let shift = usize::try_from(shift).ok()?;
    stack[start..].rotate_right(shift);
    Some(())
}

/// A stack number as a 32-bit integer; `None` when it is not integral or
/// lies outside the `i32` range.
fn to_i32(n: f64) -> Option<i32> {
    if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&n) {
        return None;
    }
    // Within the range the cast truncates towards zero, so `n` is integral
    // exactly when the truncation converts back to it.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "n is within the i32 range; a fraction is detected below"
    )]
    let i = n as i32;
    #[expect(clippy::float_cmp, reason = "integrality is an exact test")]
    let integral = f64::from(i) == n;
    integral.then_some(i)
}

/// A stack number as a non-negative count for `index`, `copy` and `roll`.
fn to_count(n: f64) -> Option<usize> {
    usize::try_from(to_i32(n)?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(src: &str, inputs: &[f64], n: usize) -> Option<Vec<f64>> {
        Program::parse(src.as_bytes())
            .expect("program parses")
            .run(inputs.iter().copied(), n)
    }

    fn parse_err(src: &str) -> ParseError {
        Program::parse(src.as_bytes()).expect_err("program is rejected")
    }

    /// A run starts from its own inputs alone: neither the values a failed
    /// run leaves on the stack nor a stack grown past the kept capacity
    /// reach the next run on the thread.
    #[test]
    fn runs_do_not_see_one_another_s_stack() {
        assert_eq!(run("{ 1 2 3 true add }", &[7.0], 1), None);
        assert_eq!(run("{ }", &[0.25], 1), Some(vec![0.25]));
        assert_eq!(run("{ }", &[], 1), None);
        let grow = "{ 1 copy 2 copy 4 copy 8 copy 16 copy 32 copy 64 copy 128 copy \
                    256 copy 512 copy 1024 copy pop }";
        assert!(run(grow, &[1.0], 1).is_some());
        assert_eq!(run("{ 2 mul }", &[0.25], 1), Some(vec![0.5]));
        assert_eq!(run("{ pop }", &[1.0], 1), None);
    }

    #[test]
    fn round_takes_the_greater_of_two_equally_near_integers() {
        assert_eq!(run("{ round }", &[2.5], 1), Some(vec![3.0]));
        assert_eq!(run("{ round }", &[-2.5], 1), Some(vec![-2.0]));
        assert_eq!(run("{ round }", &[-2.6], 1), Some(vec![-3.0]));
        assert_eq!(
            run("{ round }", &[0.499_999_999_999_999_94], 1),
            Some(vec![0.0])
        );
    }

    #[test]
    fn bitshift_fills_with_zero_bits() {
        assert_eq!(run("{ 8 2 bitshift }", &[], 1), Some(vec![32.0]));
        assert_eq!(
            run("{ -8 -1 bitshift }", &[], 1),
            Some(vec![2_147_483_644.0])
        );
        assert_eq!(run("{ 1 32 bitshift }", &[], 1), Some(vec![0.0]));
        assert_eq!(run("{ 1 -40 bitshift }", &[], 1), Some(vec![0.0]));
        assert_eq!(
            run("{ 1 31 bitshift }", &[], 1),
            Some(vec![f64::from(i32::MIN)])
        );
    }

    #[test]
    fn eq_of_different_types_is_false() {
        assert_eq!(
            run("{ 1 true eq { 1 } { 0 } ifelse }", &[], 1),
            Some(vec![0.0])
        );
        assert_eq!(
            run("{ 1 true ne { 1 } { 0 } ifelse }", &[], 1),
            Some(vec![1.0])
        );
    }

    #[test]
    fn radix_numbers_are_integers() {
        assert_eq!(run("{ 16#FF 2#101 }", &[], 2), Some(vec![255.0, 5.0]));
        assert_eq!(run("{ 16#FFFFFFFF }", &[], 1), Some(vec![-1.0]));
        assert!(matches!(parse_err("{ 37#1 }"), ParseError::UnknownWord(_)));
        assert!(matches!(parse_err("{ 16#-1 }"), ParseError::UnknownWord(_)));
    }

    #[test]
    fn names_that_rust_reads_as_numbers_are_rejected() {
        for word in ["inf", "nan", "infinity", "+inf", "NaN"] {
            assert!(
                matches!(
                    parse_err(&format!("{{ {word} }}")),
                    ParseError::UnknownWord(_)
                ),
                "{word}"
            );
        }
        assert!(matches!(
            parse_err("{ 1e400 }"),
            ParseError::NumberOutOfRange(_)
        ));
    }

    #[test]
    fn nul_separates_words_and_comments_need_not_be_utf8() {
        assert_eq!(
            run("{\0 2\0mul % caf\u{e9}\n}", &[0.25], 1),
            Some(vec![0.5])
        );
        let latin1_comment = b"{ 2 mul % caf\xe9\n }";
        let program = Program::parse(latin1_comment).expect("parses");
        assert_eq!(program.run([0.25], 1), Some(vec![0.5]));
    }

    #[test]
    fn procedures_must_be_conditional_operands() {
        assert_eq!(parse_err("{ { 1 } }"), ParseError::MisplacedProcedure);
        assert_eq!(parse_err("{ { 1 } 2 if }"), ParseError::MisplacedProcedure);
        assert_eq!(
            parse_err("{ { 1 } { 2 } if }"),
            ParseError::MisplacedProcedure
        );
        assert_eq!(
            parse_err("{ { 1 } ifelse }"),
            ParseError::MisplacedProcedure
        );
        assert_eq!(
            parse_err("{ {1} {2} {3} ifelse }"),
            ParseError::MisplacedProcedure
        );
        assert_eq!(parse_err("{ true if }"), ParseError::MisplacedProcedure);
    }

    #[test]
    fn program_structure_errors() {
        assert_eq!(parse_err(""), ParseError::NoProcedure);
        assert_eq!(parse_err("2 mul"), ParseError::NoProcedure);
        assert_eq!(parse_err("{ 2 mul"), ParseError::Unbalanced);
        assert_eq!(parse_err("{ 2 mul } 3"), ParseError::TrailingTokens);
        assert!(matches!(
            parse_err("{ frobnicate }"),
            ParseError::UnknownWord(w) if w == "frobnicate"
        ));
    }

    #[test]
    fn an_over_long_program_is_rejected_before_it_runs() {
        let src = format!("{{{}}}", " 1 pop".repeat(MAX_PS_TOKENS / 2));
        assert!(matches!(parse_err(&src), ParseError::TooLong(_)));
    }

    /// `n j roll` rotates the top `n` entries by `j` modulo `n` for a `j`
    /// within, below and beyond `(−n, n)`.
    #[test]
    fn roll_shifts_by_j_modulo_n() {
        for n in 1..=4_i64 {
            for j in -9..=9_i64 {
                let src = format!("{{ 1 2 3 4 {n} {j} roll }}");
                let mut want = vec![1.0, 2.0, 3.0, 4.0];
                let start = usize::try_from(4 - n).unwrap();
                let shift = usize::try_from(j.rem_euclid(n)).unwrap();
                want[start..].rotate_right(shift);
                assert_eq!(run(&src, &[], 4), Some(want), "{n} {j} roll");
            }
        }
    }

    /// An integer operand is integral and within the `i32` range; `-0` is 0.
    #[test]
    fn integer_operands_are_integral_i32() {
        assert_eq!(to_i32(-0.0), Some(0));
        assert_eq!(to_i32(7.0), Some(7));
        assert_eq!(to_i32(-7.0), Some(-7));
        assert_eq!(to_i32(f64::from(i32::MAX)), Some(i32::MAX));
        assert_eq!(to_i32(f64::from(i32::MIN)), Some(i32::MIN));
        for bad in [
            2.5,
            -0.5,
            f64::from(i32::MAX) + 1.0,
            f64::from(i32::MIN) - 1.0,
            f64::NAN,
            f64::INFINITY,
        ] {
            assert_eq!(to_i32(bad), None, "{bad}");
        }
    }

    /// A stack doubled to 65 536 entries and rolled at depth 50 000 a
    /// hundred times moves five million entries in about 120 tokens: the
    /// run spends its fuel and is abandoned, and the program's cost is the
    /// fuel limit.
    #[test]
    fn deep_rolls_exhaust_the_fuel() {
        let mut src: String = std::iter::once("{".to_owned())
            .chain((0..16).map(|k| format!(" {} copy", 1u32 << k)))
            .collect();
        src.push_str(&" 50000 1 roll".repeat(100));
        src.push_str(" }");
        let program = Program::parse(src.as_bytes()).expect("parses");
        assert_eq!(program.cost(), MAX_PS_FUEL);
        assert_eq!(program.run([0.5], 1), None);
    }

    /// The cost charges `copy` and `roll` the literal count before them, and
    /// a computed count the stack bound.
    #[test]
    fn cost_charges_stack_operators_their_count() {
        let cost = |src: &str| Program::parse(src.as_bytes()).expect("parses").cost();
        assert_eq!(cost("{ 0 0 0 4 -1 roll }"), 6 + 4);
        assert_eq!(cost("{ 3 copy }"), 2 + 3);
        assert_eq!(cost("{ dup 2 1 add copy }"), 5 + MAX_PS_STACK as u64);
        assert_eq!(cost("{ 4 dup 1 roll }"), 4 + MAX_PS_STACK as u64);
        assert_eq!(cost("{ 1 index }"), 2);
    }

    #[test]
    fn nested_conditionals_run_the_selected_branch() {
        let src = "{ dup 0.5 lt { 0.25 lt { 1 } { 2 } ifelse } { pop 3 } ifelse }";
        assert_eq!(run(src, &[0.1], 1), Some(vec![1.0]));
        assert_eq!(run(src, &[0.3], 1), Some(vec![2.0]));
        assert_eq!(run(src, &[0.9], 1), Some(vec![3.0]));
    }

    #[test]
    fn boolean_results_and_underflow_fail() {
        assert_eq!(run("{ true }", &[], 1), None);
        assert_eq!(run("{ pop }", &[], 1), None);
        assert_eq!(run("{ 1 index }", &[0.5], 1), None);
        assert_eq!(run("{ 2 copy }", &[0.5], 1), None);
    }

    /// A chain of `levels` stops, each nested in the `else` branch of the
    /// one before: `x <= k` yields `k` for the first such `k` in
    /// `1..=levels`, and `levels + 1` past the last.
    fn stop_chain(levels: usize) -> String {
        use std::fmt::Write as _;
        let mut opens = String::new();
        for k in 1..=levels {
            write!(opens, " dup {k} le {{ pop {k} }} {{").expect("a String accepts writes");
        }
        let closes = " } ifelse".repeat(levels);
        format!("{{{opens} pop {}{closes} }}", levels + 1)
    }

    /// `f` on a thread whose stack is far smaller than one native frame
    /// per nesting level would need.
    fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(f)
            .expect("spawn")
            .join()
            .expect("no stack overflow")
    }

    #[test]
    fn a_thousand_nested_conditionals_parse_and_run() {
        let src = stop_chain(1000);
        let outs = on_small_stack(move || {
            let program = Program::parse(src.as_bytes()).expect("parses");
            [0.5, 500.5, 1000.0, 2000.0].map(|x| program.run([x], 1))
        });
        assert_eq!(
            outs,
            [
                Some(vec![1.0]),
                Some(vec![501.0]),
                Some(vec![1000.0]),
                Some(vec![1001.0])
            ]
        );
    }

    /// Conditionals that do not end their procedure resume it after the
    /// nested procedure finishes, at any depth.
    #[test]
    fn deep_conditionals_resume_their_procedures() {
        let depth = 1000;
        let mut src = String::from("{");
        src.push_str(&" true {".repeat(depth));
        src.push_str(" 1");
        src.push_str(&" } if 1 add".repeat(depth));
        src.push_str(" }");
        let out =
            on_small_stack(move || Program::parse(src.as_bytes()).expect("parses").run([], 1));
        assert_eq!(out, Some(vec![1001.0]));
    }

    /// Nesting is bounded by the token count alone: a program nested as
    /// deep as the token limit allows parses, costs and runs without native
    /// recursion, and one past the limit is refused before parsing.
    #[test]
    fn nesting_is_bounded_by_the_token_limit() {
        // Ten tokens a level, four around them.
        let levels = (MAX_PS_TOKENS - 4) / 10;
        let within = stop_chain(levels);
        let past = stop_chain(MAX_PS_TOKENS / 10);
        let (run_within, cost_within, refused) = on_small_stack(move || {
            let program = Program::parse(within.as_bytes()).expect("parses");
            (
                program.run([3.5], 1),
                program.cost(),
                Program::parse(past.as_bytes()).err(),
            )
        });
        assert_eq!(run_within, Some(vec![4.0]));
        // Each level costs `dup k le`, the `ifelse` and `pop k`; the
        // innermost procedure `pop n`.
        assert_eq!(cost_within, 6 * levels as u64 + 2);
        assert!(matches!(refused, Some(ParseError::TooLong(_))));
    }
}

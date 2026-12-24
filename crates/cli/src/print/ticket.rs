//! The Print Schema ticket of a print job: the document that tells a
//! Windows queue how many copies to make and whether to print on both
//! sides.  The queue's driver maps its elements to the printer's own job
//! attributes; an element left out leaves the queue's setting.
//!
//! The ticket holds numbers and fixed keywords only.  The job's name is
//! not part of it, so no text of the user's reaches the XML.

use std::fmt::Write as _;

use super::Duplex;

/// The XML declaration and the opening tag of the ticket's root element,
/// with the namespaces of the framework (`psf`), of the keywords (`psk`)
/// and of the value types (`xsi`, `xsd`).
const OPEN: &str = concat!(
    r#"<?xml version="1.0" encoding="UTF-8"?>"#,
    r#"<psf:PrintTicket"#,
    r#" xmlns:psf="http://schemas.microsoft.com/windows/2003/08/printing/printschemaframework""#,
    r#" xmlns:psk="http://schemas.microsoft.com/windows/2003/08/printing/printschemakeywords""#,
    r#" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance""#,
    r#" xmlns:xsd="http://www.w3.org/2001/XMLSchema""#,
    r#" version="1">"#,
);

/// The closing tag of the ticket's root element.
const CLOSE: &str = "</psf:PrintTicket>";

/// The option of `psk:JobDuplexAllDocumentsContiguously` for `duplex`.
const fn duplex_option(duplex: Duplex) -> &'static str {
    match duplex {
        Duplex::Long => "psk:TwoSidedLongEdge",
        Duplex::Short => "psk:TwoSidedShortEdge",
    }
}

/// The print ticket of a job of `copies` copies printed two-sided as
/// `duplex` says, each left to the queue when not given: a complete
/// `psf:PrintTicket` document in UTF-8, never empty.
pub(crate) fn print_ticket(copies: Option<u32>, duplex: Option<Duplex>) -> String {
    let mut ticket = String::from(OPEN);
    if let Some(copies) = copies {
        let _ = write!(
            ticket,
            r#"<psf:ParameterInit name="psk:JobCopiesAllDocuments"><psf:Value xsi:type="xsd:integer">{copies}</psf:Value></psf:ParameterInit>"#
        );
    }
    if let Some(duplex) = duplex {
        let _ = write!(
            ticket,
            r#"<psf:Feature name="psk:JobDuplexAllDocumentsContiguously"><psf:Option name="{}"/></psf:Feature>"#,
            duplex_option(duplex)
        );
    }
    ticket.push_str(CLOSE);
    ticket
}

#[cfg(test)]
mod tests {
    use super::print_ticket;
    use crate::print::Duplex;

    /// A job with no option is the root element alone, with its
    /// namespaces: the queue's settings hold.
    #[test]
    fn a_job_without_options_is_an_empty_ticket_element() {
        let ticket = print_ticket(None, None);
        assert!(
            ticket.starts_with(r#"<?xml version="1.0" encoding="UTF-8"?><psf:PrintTicket "#),
            "{ticket}"
        );
        assert!(ticket.ends_with("</psf:PrintTicket>"), "{ticket}");
        for namespace in [
            r#"xmlns:psf="http://schemas.microsoft.com/windows/2003/08/printing/printschemaframework""#,
            r#"xmlns:psk="http://schemas.microsoft.com/windows/2003/08/printing/printschemakeywords""#,
            r#"xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance""#,
            r#"xmlns:xsd="http://www.w3.org/2001/XMLSchema""#,
            r#" version="1">"#,
        ] {
            assert!(ticket.contains(namespace), "{namespace} in {ticket}");
        }
        assert!(!ticket.contains("ParameterInit"), "{ticket}");
        assert!(!ticket.contains("Feature"), "{ticket}");
    }

    #[test]
    fn copies_are_a_parameter() {
        let ticket = print_ticket(Some(2), None);
        assert!(
            ticket.contains(
                r#"<psf:ParameterInit name="psk:JobCopiesAllDocuments"><psf:Value xsi:type="xsd:integer">2</psf:Value></psf:ParameterInit>"#
            ),
            "{ticket}"
        );
        assert!(!ticket.contains("Feature"), "{ticket}");
        assert!(print_ticket(Some(9999), None).contains(">9999</psf:Value>"));
    }

    #[test]
    fn duplex_is_a_feature() {
        for (duplex, option) in [
            (Duplex::Long, "psk:TwoSidedLongEdge"),
            (Duplex::Short, "psk:TwoSidedShortEdge"),
        ] {
            let ticket = print_ticket(None, Some(duplex));
            let feature = format!(
                r#"<psf:Feature name="psk:JobDuplexAllDocumentsContiguously"><psf:Option name="{option}"/></psf:Feature>"#
            );
            assert!(ticket.contains(&feature), "{ticket}");
            assert!(!ticket.contains("ParameterInit"), "{ticket}");
        }
        assert!(!print_ticket(Some(3), None).contains("JobDuplex"));
        let both = print_ticket(Some(2), Some(Duplex::Long));
        assert!(
            both.contains("JobCopiesAllDocuments") && both.contains("psk:TwoSidedLongEdge"),
            "{both}"
        );
        assert!(both.ends_with("</psf:PrintTicket>"), "{both}");
    }
}

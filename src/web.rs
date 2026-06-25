use scraper::{Html, Selector};

/// Extract readable main text from an HTML document.
/// Prefers <article>/<main>; ignores script/style/nav/header/footer; emits block text.
pub fn extract_main_text(html: &str) -> String {
    let doc = Html::parse_document(html);

    // Choose the root subtree: first <article>, else first <main>, else <body>.
    let root_sel = ["article", "main", "body"]
        .iter()
        .find_map(|tag| {
            let sel = Selector::parse(tag).ok()?;
            doc.select(&sel).next().map(|_| Selector::parse(tag).unwrap())
        });
    let Some(root_sel) = root_sel else {
        return String::new();
    };
    let Some(root) = doc.select(&root_sel).next() else {
        return String::new();
    };

    // Ancestor tags whose text we must exclude.
    let skip = ["script", "style", "noscript", "nav", "header", "footer"];
    let block_sel = Selector::parse("p, h1, h2, h3, h4, h5, h6, li, blockquote, pre").unwrap();

    let mut blocks: Vec<String> = Vec::new();
    for el in root.select(&block_sel) {
        // Skip if any ancestor is an excluded tag.
        let mut excluded = false;
        let mut cur = el.parent();
        while let Some(node) = cur {
            if let Some(e) = scraper::ElementRef::wrap(node) {
                if skip.contains(&e.value().name()) {
                    excluded = true;
                    break;
                }
            }
            cur = node.parent();
        }
        if excluded {
            continue;
        }
        let text: String = el.text().collect::<Vec<_>>().join(" ");
        let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            blocks.push(collapsed);
        }
    }
    blocks.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::extract_main_text;

    #[test]
    fn extracts_article_text_and_drops_noise() {
        let html = r#"
            <html><head><style>.x{}</style><title>t</title></head>
            <body>
              <nav>menu junk</nav>
              <article>
                <h1>The Title</h1>
                <p>Hello   world.</p>
                <script>evil()</script>
                <p>Second paragraph.</p>
              </article>
              <footer>footer junk</footer>
            </body></html>
        "#;
        let out = extract_main_text(html);
        assert_eq!(out, "The Title\n\nHello world.\n\nSecond paragraph.");
    }

    #[test]
    fn falls_back_to_body_without_article() {
        let html = "<html><body><p>Only body.</p><p>Two.</p></body></html>";
        assert_eq!(extract_main_text(html), "Only body.\n\nTwo.");
    }

    #[test]
    fn empty_on_no_text() {
        assert_eq!(extract_main_text("<html><body></body></html>"), "");
    }
}

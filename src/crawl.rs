use scraper::{ElementRef, Html, Selector};

fn split_url(u: &str) -> Option<(String, String, String)> {
    let (scheme, rest) = u.split_once("://")?;
    let (host, path) = match rest.find('/') {
        Some(i) => (rest[..i].to_string(), rest[i..].to_string()),
        None => (rest.to_string(), "/".to_string()),
    };
    Some((scheme.to_string(), host, path))
}

fn collapse_dots(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "." | "" => {}
            ".." => { out.pop(); }
            s => out.push(s),
        }
    }
    format!("/{}", out.join("/"))
}

pub fn resolve_url(base: &str, href: &str) -> Option<String> {
    let href = href.split('#').next().unwrap_or("").trim();
    if href.is_empty() { return None; }
    let lower = href.to_ascii_lowercase();
    if lower.starts_with("mailto:") || lower.starts_with("tel:") || lower.starts_with("javascript:") || lower.starts_with("data:") {
        return None;
    }
    if href.contains("://") {
        return if lower.starts_with("http://") || lower.starts_with("https://") { Some(href.to_string()) } else { None };
    }
    let (scheme, host, base_path) = split_url(base)?;
    if let Some(rest) = href.strip_prefix("//") {
        return Some(format!("{scheme}://{rest}"));
    }
    let path = if href.starts_with('/') {
        href.to_string()
    } else {
        let dir = match base_path.rfind('/') { Some(i) => base_path[..=i].to_string(), None => "/".to_string() };
        format!("{dir}{href}")
    };
    Some(format!("{scheme}://{host}{}", collapse_dots(&path)))
}

pub fn normalize_url(url: &str) -> String {
    let u = url.split('#').next().unwrap_or("");
    match u.split_once("://") {
        Some((scheme, rest)) => {
            let (host, path) = match rest.find('/') {
                Some(i) => (rest[..i].to_lowercase(), rest[i..].to_string()),
                None => (rest.to_lowercase(), String::new()),
            };
            let path = if path.len() > 1 && path.ends_with('/') { path.trim_end_matches('/').to_string() } else { path };
            format!("{scheme}://{host}{path}")
        }
        None => u.to_string(),
    }
}

pub fn extract_links(html: &str, base: &str) -> Vec<String> {
    let doc = Html::parse_document(html);
    let sel = Selector::parse("a[href]").unwrap();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for a in doc.select(&sel) {
        if let Some(link) = a.value().attr("href").and_then(|h| resolve_url(base, h)) {
            if seen.insert(normalize_url(&link)) { out.push(link); }
        }
    }
    out
}

fn inline(el: ElementRef, base: &str, out: &mut String) {
    for child in el.children() {
        if let Some(ce) = ElementRef::wrap(child) {
            match ce.value().name() {
                "a" => {
                    let t = ce.text().collect::<String>();
                    match ce.value().attr("href").and_then(|h| resolve_url(base, h)) {
                        Some(href) => out.push_str(&format!("[{}]({href})", t.trim())),
                        None => out.push_str(t.trim()),
                    }
                }
                "strong" | "b" => out.push_str(&format!("**{}**", ce.text().collect::<String>().trim())),
                "em" | "i" => out.push_str(&format!("*{}*", ce.text().collect::<String>().trim())),
                "code" => out.push_str(&format!("`{}`", ce.text().collect::<String>())),
                "img" => {
                    if let Some(src) = ce.value().attr("src").and_then(|s| resolve_url(base, s)) {
                        out.push_str(&format!("![{}]({src})", ce.value().attr("alt").unwrap_or("")));
                    }
                }
                _ => inline(ce, base, out),
            }
        } else if let Some(t) = child.value().as_text() {
            let s = t.trim();
            if !s.is_empty() { out.push_str(s); out.push(' '); }
        }
    }
}

fn walk(el: ElementRef, base: &str, out: &mut String) {
    let name = el.value().name();
    if matches!(name, "script" | "style" | "nav" | "header" | "footer" | "aside" | "noscript") { return; }
    match name {
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
            let level = name[1..].parse::<usize>().unwrap_or(1);
            out.push_str(&format!("\n\n{} {}\n\n", "#".repeat(level), el.text().collect::<String>().trim()));
        }
        "p" => { out.push_str("\n\n"); inline(el, base, out); out.push_str("\n\n"); }
        "br" => out.push('\n'),
        "hr" => out.push_str("\n\n---\n\n"),
        "pre" => out.push_str(&format!("\n\n```\n{}\n```\n\n", el.text().collect::<String>().trim_end())),
        "blockquote" => { out.push_str("\n\n> "); inline(el, base, out); out.push_str("\n\n"); }
        "ul" | "ol" => {
            out.push('\n');
            let mut i = 0;
            for li in el.children().filter_map(ElementRef::wrap).filter(|e| e.value().name() == "li") {
                i += 1;
                let marker = if name == "ol" { format!("{i}. ") } else { "- ".to_string() };
                out.push('\n'); out.push_str(&marker); inline(li, base, out);
            }
            out.push_str("\n\n");
        }
        _ => {
            for child in el.children() {
                if let Some(ce) = ElementRef::wrap(child) {
                    walk(ce, base, out);
                } else if let Some(t) = child.value().as_text() {
                    let s = t.trim();
                    if !s.is_empty() { out.push_str(s); out.push(' '); }
                }
            }
        }
    }
}

pub fn html_to_markdown(html: &str, base: &str) -> String {
    let doc = Html::parse_document(html);
    let sel = Selector::parse("article, main, body").unwrap();
    let mut out = String::new();
    if let Some(root) = doc.select(&sel).next() {
        walk(root, base, &mut out);
    }
    // collapse 3+ newlines to 2
    let mut collapsed = String::new();
    let mut nl = 0;
    for ch in out.chars() {
        if ch == '\n' { nl += 1; if nl <= 2 { collapsed.push(ch); } } else { nl = 0; collapsed.push(ch); }
    }
    collapsed.trim().to_string()
}

pub fn parse_robots(txt: &str, ua: &str) -> Vec<String> {
    let ua = ua.to_lowercase();
    let mut disallow = Vec::new();
    let mut applies = false;
    for line in txt.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let low = line.to_lowercase();
        if let Some(v) = low.strip_prefix("user-agent:") {
            let v = v.trim();
            applies = v == "*" || (!v.is_empty() && ua.contains(v));
        } else if applies {
            if let Some(v) = low.strip_prefix("disallow:") {
                let p = v.trim();
                if !p.is_empty() { disallow.push(p.to_string()); }
            }
        }
    }
    disallow
}

pub fn robots_allows(disallowed: &[String], path: &str) -> bool {
    !disallowed.iter().any(|d| path.starts_with(d.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_url_cases() {
        let b = "https://ex.com/docs/a.html";
        assert_eq!(resolve_url(b, "https://other.com/x").as_deref(), Some("https://other.com/x"));
        assert_eq!(resolve_url(b, "//cdn.com/y").as_deref(), Some("https://cdn.com/y"));
        assert_eq!(resolve_url(b, "/root").as_deref(), Some("https://ex.com/root"));
        assert_eq!(resolve_url(b, "b.html").as_deref(), Some("https://ex.com/docs/b.html"));
        assert_eq!(resolve_url(b, "../c.html").as_deref(), Some("https://ex.com/c.html"));
        assert_eq!(resolve_url(b, "b.html#frag").as_deref(), Some("https://ex.com/docs/b.html"));
        assert_eq!(resolve_url(b, "mailto:x@y.com"), None);
        assert_eq!(resolve_url(b, "javascript:void(0)"), None);
    }

    #[test]
    fn normalize_url_dedups() {
        assert_eq!(normalize_url("https://EX.com/a/"), "https://ex.com/a");
        assert_eq!(normalize_url("https://ex.com/a#top"), "https://ex.com/a");
        assert_eq!(normalize_url("https://ex.com/"), "https://ex.com/");
    }

    #[test]
    fn extract_links_resolves_and_dedups() {
        let html = r#"<a href="/x">X</a><a href="y.html">Y</a><a href="/x">dup</a><a href="mailto:a@b">m</a>"#;
        let links = extract_links(html, "https://ex.com/p/");
        assert!(links.contains(&"https://ex.com/x".to_string()));
        assert!(links.contains(&"https://ex.com/p/y.html".to_string()));
        assert_eq!(links.iter().filter(|l| l.ends_with("/x")).count(), 1); // deduped
        assert!(!links.iter().any(|l| l.contains("mailto"))); // scheme filtered
    }

    #[test]
    fn html_to_markdown_basic() {
        let html = r#"<body><nav>skip</nav><article><h1>Title</h1><p>Hello <a href="/l">link</a> <strong>bold</strong></p><ul><li>one</li><li>two</li></ul><pre>code line</pre></article></body>"#;
        let md = html_to_markdown(html, "https://ex.com/");
        assert!(md.contains("# Title"));
        assert!(md.contains("[link](https://ex.com/l)"));
        assert!(md.contains("**bold**"));
        assert!(md.contains("- one") && md.contains("- two"));
        assert!(md.contains("```") && md.contains("code line"));
        assert!(!md.contains("skip")); // nav stripped
    }

    #[test]
    fn robots_parse_and_allow() {
        let txt = "User-agent: *\nDisallow: /private\nDisallow: /tmp\n";
        let d = parse_robots(txt, "kirby-crawler");
        assert!(d.contains(&"/private".to_string()));
        assert!(!robots_allows(&d, "/private/x"));
        assert!(robots_allows(&d, "/ok"));
    }
}

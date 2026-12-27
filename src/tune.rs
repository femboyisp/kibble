//! `kibble tune` — generate the Unsloth sprint curriculum + config.yaml from the built
//! dataset, mapping phases to sources via [tune].phase.

use crate::config::TunePhase;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

/// Group the dataset rows into phases by source. Returns `(phase_name, rows)` for each
/// non-empty phase, in `[[tune.phase]]` order; a phase whose sources contribute no rows is
/// skipped. `rows[i]` corresponds to `sources[i]` (parallel).
pub fn plan_phases(
    rows: &[String],
    sources: &[String],
    phases: &[TunePhase],
) -> Vec<(String, Vec<String>)> {
    plan_phases_with_missing(rows, sources, phases, |_| {})
}

fn plan_phases_with_missing(
    rows: &[String],
    sources: &[String],
    phases: &[TunePhase],
    mut on_missing: impl FnMut(&str),
) -> Vec<(String, Vec<String>)> {
    let mut by_source: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (r, s) in rows.iter().zip(sources.iter()) {
        by_source.entry(s.as_str()).or_default().push(r.as_str());
    }
    let mut out = Vec::new();
    for p in phases {
        let mut lines: Vec<String> = Vec::new();
        for src in &p.sources {
            if let Some(rs) = by_source.get(src.as_str()) {
                lines.extend(rs.iter().map(|s| s.to_string()));
            } else {
                on_missing(src);
            }
        }
        if !lines.is_empty() {
            out.push((p.name.clone(), lines));
        }
    }
    out
}

/// Read the built dataset + source manifest, write the sprint curriculum + config.yaml.
pub fn run_tune(repo_root: &Path) -> io::Result<()> {
    let cfg = crate::config::load_config(&repo_root.join(crate::config::CONFIG_FILE));
    let tune = cfg.tune.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
        "no [tune] table in kibble.toml — see docs/TUNE.md"))?;
    let ds = repo_root.join(&cfg.paths.dataset_dir);
    let rows: Vec<String> = std::fs::read_to_string(ds.join("train.jsonl"))
        .map_err(|_| io::Error::new(io::ErrorKind::NotFound, "missing train.jsonl — run `kibble build` first"))?
        .lines().map(|l| l.to_string()).collect();
    let sources: Vec<String> = std::fs::read_to_string(ds.join("train.sources.jsonl"))
        .map_err(|_| io::Error::new(io::ErrorKind::NotFound, "missing train.sources.jsonl — run `kibble build` first"))?
        .lines().map(|l| l.to_string()).collect();
    if rows.len() != sources.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("train.jsonl ({}) / train.sources.jsonl ({}) out of sync — re-run `kibble build`", rows.len(), sources.len())));
    }
    let emitted = plan_phases_with_missing(&rows, &sources, &tune.phase, |src| {
        eprintln!("kibble: tune — source '{src}' has no rows in the dataset");
    });
    if emitted.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "no rows matched any [tune.phase].sources — check your source names"));
    }

    let out_dir = repo_root.join(&tune.out);
    for (name, lines) in &emitted {
        let dir = out_dir.join("sprint").join(name);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("train.jsonl"), lines.join("\n") + "\n")?;
        println!("  {name}: {} rows", lines.len());
    }
    // phase0-smoke: first smoke_rows of the first non-empty phase.
    let smoke: Vec<&String> = emitted[0].1.iter().take(tune.smoke_rows).collect();
    let smoke_dir = out_dir.join("sprint").join("phase0-smoke");
    std::fs::create_dir_all(&smoke_dir)?;
    std::fs::write(smoke_dir.join("train.jsonl"),
        smoke.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n") + "\n")?;

    // config.yaml (pretty JSON == valid YAML for the trainer's yaml.safe_load).
    let by_name: std::collections::HashMap<&str, &crate::config::TunePhase> =
        tune.phase.iter().map(|p| (p.name.as_str(), p)).collect();
    let phase_json: Vec<serde_json::Value> = emitted.iter().map(|(name, _)| {
        let p = by_name[name.as_str()];
        serde_json::json!({
            "name": name,
            "train_path": format!("sprint/{name}/train.jsonl"),
            "output_dir": name,
            "max_steps": p.max_steps,
            "resume_from": p.resume_from,
        })
    }).collect();
    let config = serde_json::json!({
        "model_name": tune.model,
        "trust_remote_code": true,
        "load_in_4bit": true,
        "r": tune.r,
        "lora_alpha": tune.lora_alpha,
        "lora_dropout": tune.lora_dropout,
        "sprint": {
            "max_seq_length": tune.max_seq_length,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "learning_rate": tune.learning_rate,
            "phases": phase_json,
        }
    });
    std::fs::write(out_dir.join("config.yaml"), serde_json::to_string_pretty(&config)?)?;
    println!("Wrote {} -> sprint/ + config.yaml. Next: kibble pack -> upload -> run the trainer.", out_dir.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phase(name: &str, sources: &[&str]) -> TunePhase {
        TunePhase { name: name.into(), sources: sources.iter().map(|s| s.to_string()).collect(), max_steps: 100, resume_from: None }
    }

    #[test]
    fn plan_phases_groups_by_source_in_order() {
        let rows: Vec<String> = vec!["R0".into(), "R1".into(), "R2".into(), "R3".into()];
        let sources = vec!["a".to_string(), "a".into(), "b".into(), "b".into()];
        let phases = vec![phase("p1", &["a"]), phase("p2", &["b"]), phase("p3", &["missing"])];
        let out = plan_phases(&rows, &sources, &phases);
        assert_eq!(out.len(), 2, "empty phase (missing source) is skipped");
        assert_eq!(out[0], ("p1".to_string(), vec!["R0".to_string(), "R1".to_string()]));
        assert_eq!(out[1], ("p2".to_string(), vec!["R2".to_string(), "R3".to_string()]));
    }

    #[test]
    fn repeated_sources_keep_row_and_warning_order() {
        let rows = ["r0".into(), "r1".into(), "r2".into()];
        let sources = ["a".into(), "b".into(), "a".into()];
        let phases = [
            phase("empty", &["x"]),
            phase("train", &["b", "y", "a", "x", "b"]),
        ];
        let mut missing = Vec::new();
        let plan = plan_phases_with_missing(&rows, &sources, &phases, |src| {
            missing.push(src.to_owned());
        });
        assert_eq!(missing, ["x", "y", "x"]);
        assert_eq!(plan, plan_phases(&rows, &sources, &phases));
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].0, "train");
        assert_eq!(plan[0].1, ["r1", "r0", "r2", "r1"]);
    }

    #[tokio::test]
    async fn run_tune_writes_sprint_and_config() {
        let dir = std::env::temp_dir().join(format!("kibble_tune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ds = dir.join("data/datasets/unsloth");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::write(ds.join("train.jsonl"),
            "{\"messages\":[{\"role\":\"user\",\"content\":\"q0\"}]}\n{\"messages\":[{\"role\":\"user\",\"content\":\"q1\"}]}\n{\"messages\":[{\"role\":\"user\",\"content\":\"q2\"}]}\n").unwrap();
        std::fs::write(ds.join("train.sources.jsonl"), "a\na\nb\n").unwrap();
        std::fs::write(dir.join(crate::config::CONFIG_FILE), concat!(
            "[tune]\nmodel = \"m\"\nsmoke_rows = 1\nout = \"data/tune\"\n",
            "[[tune.phase]]\nname = \"phase1\"\nsources = [\"missing\", \"a\"]\nmax_steps = 300\n",
            "[[tune.phase]]\nname = \"phase2\"\nsources = [\"b\"]\nmax_steps = 400\nresume_from = \"phase1\"\n",
        )).unwrap();

        run_tune(&dir).unwrap();
        let p1 = std::fs::read_to_string(dir.join("data/tune/sprint/phase1/train.jsonl")).unwrap();
        assert_eq!(p1.lines().count(), 2, "phase1 = the two 'a' rows");
        assert!(p1.contains("q0") && p1.contains("q1") && !p1.contains("q2"));
        let p2 = std::fs::read_to_string(dir.join("data/tune/sprint/phase2/train.jsonl")).unwrap();
        assert_eq!(p2.lines().count(), 1);
        assert!(p2.contains("q2"));
        let smoke = std::fs::read_to_string(dir.join("data/tune/sprint/phase0-smoke/train.jsonl")).unwrap();
        assert_eq!(smoke.lines().count(), 1, "smoke = first smoke_rows of first non-empty phase");
        let cfg: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("data/tune/config.yaml")).unwrap()).unwrap(); // valid JSON == valid YAML
        assert_eq!(cfg["model_name"], "m");
        let phases = cfg["sprint"]["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["train_path"], "sprint/phase1/train.jsonl");
        assert_eq!(phases[1]["resume_from"], "phase1");

        std::fs::remove_dir_all(&dir).ok();
    }
}

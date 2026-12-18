from pathlib import Path

v = Path("/app/config.txt").read_text()
ok = "mode = fixed" in v
Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
Path("/logs/verifier/reward.txt").write_text("1" if ok else "0")
print(f"reward={'1' if ok else '0'}")
raise SystemExit(0 if ok else 1)

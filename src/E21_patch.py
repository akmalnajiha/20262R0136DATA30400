from pathlib import Path

p = Path("src/E21_extract_features.py")
s = p.read_text()

s = s.replace(
    "import argparse",
    "import argparse\nimport os",
    1
)

p.write_text(s)

s = p.read_text()
marker = "    return predictions\n"
assert s.count(marker) == 1

addition = '''
    if split_name == "validation":
        names = ["E15_A", "E15_B", "E15_C"]
        k = int(os.environ.get("E21_K", "300"))
        if k == 500:
            names.append("E14")

        for name in names:
            saved = load_json(
                CHECKPOINT_DIR/"E16_candidates"/f"{name}.json"
            )
            aligned = align_predictions(saved, query_ids)
            predictions.append([r[:k] for r in aligned])

'''
s = s.replace(marker, addition + marker, 1)
p.write_text(s)

s = p.read_text()
marker = "rank_lists=rank_lists,"
assert s.count(marker) == 1

s = s.replace(
    marker,
    "rank_lists=rank_lists[:3],",
    1
)

p.write_text(s)

s = p.read_text()
start = s.index("    if args.limit is not None:", 
                s.index("    start_time = time.time()"))
end = s.index("    output_dir.mkdir(", start)

s = s[:start] + '''
    k = int(os.environ.get("E21_K", "300"))
    suffix = "_smoke" if args.limit else ""
    output_dir = CHECKPOINT_DIR / f"E21_features_{k}{suffix}"

''' + s[end:]

p.write_text(s)

s = p.read_text()
start = s.index("    train_results = process_split(")
end = s.index("    val_results = process_split(",start)
s = s[:start] + s[end:]

start = s.index("    elapsed = time.time() - start_time")
s = s[:start] + '''
    save_json(output_dir/"E21_results.json", val_results)
    print("E21 FEATURE EXTRACTION COMPLETED")
'''

p.write_text(s)
print("E21 PATCH COMPLETED")

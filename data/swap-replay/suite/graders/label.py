def grade(output, case):
    """Pre-exec verdict check: the recorded classification must equal the frozen label."""
    return output.strip().lower() == case["label"].strip().lower()

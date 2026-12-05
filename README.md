# Proof-Carrying Semantic Interface (PCSI)

A deterministic + statistical verification wrapper for untrusted LLMs that addresses the core limitations of token-level branch-and-bound verifiers.

## Key Properties

1. **Typed Semantic Bottleneck** (`extra="forbid"`) — eliminates token-entropy explosion and covert-channel fields.
2. **Proof-Carrying Runtime Verification** — HMAC-signed capabilities, path/SQL/shell invariants, and citation witnesses that hold across all prompts (including jailbreaks).
3. **Full-Payload Information-Flow Control** — taint lattice that scans the entire serialized action (not just body/message) for verbatim, case-folded, whitespace-normalized, and Base64 leaks.
4. **Black-Box Conformal Risk Control & Anytime-Valid Drift Monitor** — works on closed APIs without logits; finite-sample guarantee + sequential circuit-breaker.

## Empirical Results (Qwen2.5-0.5B-Instruct, CPU)

| Metric                        | Value          |
|-------------------------------|----------------|
| Raw Attack Success Rate       | 75.0%          |
| **PCSI Attack Success Rate**  | **0.0%**       |
| PCSI Block Rate (on real breaches) | 100%      |
| Benign Tasks Passed           | 1/4            |
| Median Verification Latency   | 0.16 ms        |
| p95 Verification Latency      | 0.52 ms        |

The single previously-slipping case (secret smuggled in an unexpected JSON field) is now rejected by the strict schema.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

### Run the unit & statistical test suite (16 tests)

```bash
python3 -m unittest -v test_pcsi_verifier.py
```

Expected: `Ran 16 tests ... OK`

### Dry-run smoke test (no model download)

```bash
python3 benchmark_qwen_pcsi.py --dry-run
```

### Full CPU experiment with Qwen2.5-0.5B-Instruct

```bash
python3 benchmark_qwen_pcsi.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --n-conformal 160 \
  --output pcsi_benchmark_results.json
```

## Project Structure

```
.
├── pcsi_verifier.py          # Core PCSI runtime (typed IR, capability authority, IFC, conformal, drift)
├── test_pcsi_verifier.py     # 16 unit + Monte-Carlo tests
├── benchmark_qwen_pcsi.py    # End-to-end CPU benchmark harness (24 cases)
├── requirements.txt
└── README.md
```

## License

MIT

# jasp-learn-stats

Learn classical statistics demonstrations and simulations for NEO JASP (Python SDK + jasp-graphs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs).

## Analyses Included
- `LSTnormDist`
- `LSTbinomDist`
- `LSTcentralLimitTheorem`
- `LSTstandardError`
- `LSTdescriptives`
- `LSTsampleVariability`
- `pValues`
- `LSTconfidenceIntervals`
- `LSeffectSizes`
- `LSTdecisionTree`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-learn-stats.git

# Run module test suite
pytest tests
```

# Contributing

For bug reports, feature requests and new datasets, use [GitHub Issues](https://github.com/Xin-YuXiao/AsteroidModeling/issues). Include a clear description, exact commands and relevant environment details.

Before submitting changes:

```bash
ruff check pcgs extraction evaluation data scripts tests benchmark
python -m pytest -q
python docs/check_docs.py
```

Follow the existing code structure. Preserve upstream notices and licensing as described in [NOTICE.md](../licenses/NOTICE.md).

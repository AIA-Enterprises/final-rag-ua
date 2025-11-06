# Books Dataset Maintenance

The CSV exports under this directory originate from the standalone book
conversion pipeline (`book_converter_system.py`). The run on
`2025-10-19` left six rows flagged with `extraction_successful == False`:

| Failure | Cause | Notes |
| --- | --- | --- |
| `romek_poved_terapy.pdf` (×2) | AES-encrypted PDF | Reader lacked `pycryptodome` backend |
| `Как пережить трудные минуты жизни...pdf` (×2) | Corrupted structure | `pypdf` cannot locate `/Root`; source needs replacing |
| `Foundations of Addictions Counseling_CAPUZZI.pdf` (×2) | Zero-byte file | Source asset is empty |

To unblock downstream retrieval/model training we introduced
`scripts/repair_books_dataset.py`, which re-opens the flagged PDFs using
`pypdf` (with `pycryptodome` for AES support) and patches successful
extractions back into a new CSV export.

## End-to-End Rebuild Workflow

The recommended long-term fix is to regenerate the corpus from the source
directory (default `../Books/books`) using the bundled pipeline:

```powershell
# 0. Ensure required dependencies are present
.\.venv-win\Scripts\pip.exe install pypdf pycryptodome ebooklib beautifulsoup4 lxml

# 1. Run the full conversion (produces fresh CSVs and summary JSON)
.\.venv-win\Scripts\python.exe scripts\build_books_corpus.py `
  --source-dir C:\Users\Aaron\desktop\Books\books `
  --output-dir Books
```

Deliverables:

* `Books/books_complete_data_<timestamp>.csv` – regenerated master dataset.
* `Books/books_extraction_errors_<timestamp>.csv` – unresolved failures.
* `Books/books_conversion_summary_<timestamp>.json` – run metadata.

The dedicated builder handles AES-encrypted PDFs (via `pycryptodome`) and
Unicode filenames out of the box. If any files still fail, review the errors
CSV—zero-byte assets and structurally corrupted PDFs must be replaced at the
source before rerunning the pipeline.

### Gap-Fill Utility

If you need to patch an existing snapshot instead of rebuilding from scratch,
you can still invoke:

```powershell
.\.venv-win\Scripts\python.exe scripts\repair_books_dataset.py `
  --input Books\books_complete_data_20251019_154218.csv `
  --output Books\books_complete_data_repaired.csv
```

The repair helper is now optional; the primary expectation is that
`build_books_corpus.py` is executed whenever new sources are added.

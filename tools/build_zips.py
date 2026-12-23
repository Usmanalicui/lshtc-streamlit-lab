from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT.parent
EXCLUDED_PARTS = {".venv", "__pycache__"}
RAW_DATABASE_FILES = {
    "DB_LSHTC4.data",
    "DB_LSHTC4.script",
    "DB_LSHTC4.properties",
}


def build_archive(destination: Path, include_database: bool) -> None:
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for source in sorted(PROJECT.rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(PROJECT)
            if any(part in EXCLUDED_PARTS for part in relative.parts):
                continue
            if source.suffix == ".class":
                continue
            if not include_database and source.name in RAW_DATABASE_FILES:
                continue
            archive.write(source, Path(PROJECT.name) / relative)


print("Building full local bundle...", flush=True)
build_archive(OUTPUT / "LSHTC_Streamlit_Lab.zip", include_database=True)
print("Building lightweight deployment bundle...", flush=True)
build_archive(OUTPUT / "LSHTC_Streamlit_Deploy.zip", include_database=False)

for archive_path in (OUTPUT / "LSHTC_Streamlit_Lab.zip", OUTPUT / "LSHTC_Streamlit_Deploy.zip"):
    print(f"Created {archive_path} ({archive_path.stat().st_size:,} bytes)")

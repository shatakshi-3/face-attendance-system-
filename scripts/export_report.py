"""
scripts/export_report.py
Export attendance records to Excel or CSV report.

Usage:
    python scripts/export_report.py                    # Today
    python scripts/export_report.py --date 2024-01-15  # Specific date
    python scripts/export_report.py --all              # All records
    python scripts/export_report.py --format csv       # CSV output
"""

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils.db_utils import get_db_connection, get_attendance_by_date_db


def fetch_all_records() -> pd.DataFrame:
    """Pull every record from SQLite."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT name, date, time_in, confidence, camera_id FROM attendance ORDER BY timestamp"
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=["Name", "Date", "Time In", "Confidence %", "Camera"])


def fetch_date_records(target_date: str) -> pd.DataFrame:
    rows = get_attendance_by_date_db(target_date)
    if not rows:
        return pd.DataFrame(columns=["Name", "Date", "Time In", "Confidence %", "Camera"])
    df = pd.DataFrame(rows)
    df = df.rename(columns={
        "name": "Name", "date": "Date",
        "time_in": "Time In", "confidence": "Confidence %",
        "camera_id": "Camera",
    })
    return df[["Name", "Date", "Time In", "Confidence %", "Camera"]]


def export_excel(df: pd.DataFrame, path: Path) -> None:
    """Write a formatted Excel workbook."""
    with pd.ExcelWriter(str(path), engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Attendance")
        ws = writer.sheets["Attendance"]

        # Auto-fit column widths
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col) + 4
            ws.column_dimensions[col[0].column_letter].width = min(max_len, 40)

    print(f"  ✔ Excel report saved: {path}")


def export_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(str(path), index=False)
    print(f"  ✔ CSV report saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Export attendance reports")
    parser.add_argument("--date", default=None, help="Date YYYY-MM-DD (default: today)")
    parser.add_argument("--all",  action="store_true", help="Export all dates")
    parser.add_argument("--format", choices=["excel", "csv"], default="excel")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    target_date = args.date or date.today().isoformat()

    print(f"\n{'═'*50}")
    print(f"  Attendance Export")
    print(f"  Date   : {'All' if args.all else target_date}")
    print(f"  Format : {args.format.upper()}")
    print(f"{'═'*50}\n")

    df = fetch_all_records() if args.all else fetch_date_records(target_date)

    if df.empty:
        print("  No attendance records found for the selected period.")
        sys.exit(0)

    print(f"  Records found: {len(df)}")

    # Default output path
    if args.output is None:
        ext  = "xlsx" if args.format == "excel" else "csv"
        name = f"report_{'all' if args.all else target_date}.{ext}"
        out  = config.ATTENDANCE_DIR / name
    else:
        out = args.output

    if args.format == "excel":
        export_excel(df, out)
    else:
        export_csv(df, out)


if __name__ == "__main__":
    main()
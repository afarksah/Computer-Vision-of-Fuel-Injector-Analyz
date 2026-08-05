"""
ReportGenerator
===============
Tahap 5 (opsional) dari pipeline.

Generate laporan analisis dalam format:
  - TXT  : selalu dibuat
  - JSON : data terstruktur untuk integrasi sistem lain
  - HTML : laporan visual siap print / kirim via email

Format PDF bisa ditambahkan dengan library weasyprint/fpdf2
setelah HTML report selesai.
"""

import json
import datetime
from pathlib import Path
from src.utils.logger import setup_logger

logger = setup_logger("reporter")

LABEL_COLOR = {
    "NORMAL" : "#27ae60",
    "REPAIR" : "#f39c12",
    "REPLACE": "#e74c3c",
    "UNKNOWN": "#95a5a6",
}

LABEL_ICON = {
    "NORMAL" : "✅",
    "REPAIR" : "⚠️",
    "REPLACE": "❌",
    "UNKNOWN": "❓",
}


class ReportGenerator:

    def __init__(self, output_dir: Path, config=None):
        self.output_dir = output_dir
        self.config = config or {}
        self.report_dir = output_dir / "reports"
        self.report_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("ReportGenerator siap | dir: %s", self.report_dir)

    def generate(self, pipeline_result) -> dict:
        """Generate semua format laporan dan return dict path output."""
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"spray_report_{ts}"

        paths = {}
        paths["txt"]  = self._write_txt(pipeline_result, base_name)
        paths["json"] = self._write_json(pipeline_result, base_name)
        paths["html"] = self._write_html(pipeline_result, base_name)

        logger.info("📄 Laporan disimpan:")
        for fmt, path in paths.items():
            logger.info("   [%s] %s", fmt.upper(), path)

        return paths

    # ── TXT ────────────────────────────────────────────────────────────────────

    def _write_txt(self, result, base_name: str) -> Path:
        path = self.report_dir / f"{base_name}.txt"
        icon = LABEL_ICON.get(result.final_label, "?")
        lines = [
            "=" * 60,
            "  LAPORAN ANALISIS SPRAY NOZZLE INJECTOR DIESEL",
            "=" * 60,
            f"  Tanggal    : {datetime.datetime.now().strftime('%d %B %Y, %H:%M:%S')}",
            f"  Input      : {result.input_path}",
            f"  Jumlah frame: {len(result.results)}",
            "",
            f"  STATUS AKHIR : {icon} {result.final_label}",
            f"  Confidence   : {result.final_confidence:.1%}",
            f"  Total waktu  : {result.total_time_s:.2f} detik",
        ]

        if result.avg_features and result.avg_features.spray_present:
            f = result.avg_features
            lines += [
                "",
                "  ── RATA-RATA FITUR ──────────────────────────────",
                f"  Cone Angle    : {f.cone_angle:.2f}°  (target ~15°)",
                f"  Symmetry Index: {f.symmetry_index:.4f}  (min: 0.80)",
                f"  Coverage Area : {f.coverage_area:.0f} px²",
                f"  Spray Density : {f.spray_density:.4f}",
                f"  Est. Droplets : {f.droplet_count}",
                f"  Leakage       : {'Ya' if f.has_leakage else 'Tidak'}",
            ]

        # Ambil issues dari frame terakhir yang punya masalah
        for r in reversed(result.results):
            if r.issues:
                lines += ["", "  ── MASALAH TERDETEKSI ───────────────────────────"]
                lines += [f"  • {i}" for i in r.issues]
                lines += ["", "  ── REKOMENDASI ──────────────────────────────────"]
                lines += [f"  → {rec}" for rec in r.recommendations]
                break

        lines += ["", "=" * 60, "  End of Report", "=" * 60]

        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    # ── JSON ───────────────────────────────────────────────────────────────────

    def _write_json(self, result, base_name: str) -> Path:
        path = self.report_dir / f"{base_name}.json"

        avg_f = None
        if result.avg_features:
            f = result.avg_features
            avg_f = {
                "cone_angle"     : f.cone_angle,
                "symmetry_index" : f.symmetry_index,
                "coverage_area"  : f.coverage_area,
                "spray_density"  : f.spray_density,
                "droplet_count"  : f.droplet_count,
                "has_leakage"    : f.has_leakage,
                "spray_present"  : f.spray_present,
            }

        last_issues = []
        last_recs   = []
        for r in reversed(result.results):
            if r.issues:
                last_issues = r.issues
                last_recs   = r.recommendations
                break

        payload = {
            "timestamp"        : datetime.datetime.now().isoformat(),
            "input_path"       : result.input_path,
            "final_label"      : result.final_label,
            "final_confidence" : result.final_confidence,
            "total_frames"     : len(result.results),
            "total_time_s"     : result.total_time_s,
            "avg_features"     : avg_f,
            "issues"           : last_issues,
            "recommendations"  : last_recs,
            "frame_details"    : [
                {
                    "frame"      : r.frame_count,
                    "label"      : r.label,
                    "confidence" : r.confidence,
                    "time_ms"    : round(r.processing_time_ms, 2),
                }
                for r in result.results
            ],
        }

        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ── HTML ───────────────────────────────────────────────────────────────────

    def _write_html(self, result, base_name: str) -> Path:
        path = self.report_dir / f"{base_name}.html"
        color = LABEL_COLOR.get(result.final_label, "#95a5a6")
        icon  = LABEL_ICON.get(result.final_label, "❓")
        target_angle = self.config.get(
            "target_cone_angle",
            15
        )

        f     = result.avg_features
        avg_section = ""
        if f and f.spray_present:
            avg_section = f"""
            <h3>Rata-rata Fitur Spray</h3>
            <table>
              <tr><th>Parameter</th><th>Nilai</th><th>Target/Min</th><th>Status</th></tr>
              <tr>
                <td>Cone Angle</td>
                <td>{f.cone_angle:.2f}°</td>
                <td>~15°</td>
                <td>{"✅" if abs(f.cone_angle - target_angle) <= 5 else "⚠️"}</td>
              </tr>
              <tr>
                <td>Symmetry Index</td>
                <td>{f.symmetry_index:.4f}</td>
                <td>≥ 0.80</td>
                <td>{"✅" if f.symmetry_index >= 0.80 else "⚠️"}</td>
              </tr>
              <tr>
                <td>Spray Density</td>
                <td>{f.spray_density:.4f}</td>
                <td>0.20 – 0.85</td>
                <td>{"✅" if 0.20 <= f.spray_density <= 0.85 else "⚠️"}</td>
              </tr>
              <tr>
                <td>Coverage Area</td>
                <td>{f.coverage_area:.0f} px²</td>
                <td>—</td>
                <td>—</td>
              </tr>
              <tr>
                <td>Est. Droplets</td>
                <td>{f.droplet_count}</td>
                <td>—</td>
                <td>—</td>
              </tr>
              <tr>
                <td>Leakage</td>
                <td>{"Ya" if f.has_leakage else "Tidak"}</td>
                <td>Tidak</td>
                <td>{"⚠️" if f.has_leakage else "✅"}</td>
              </tr>
            </table>
            """

        last_issues = []
        last_recs   = []
        for r in reversed(result.results):
            if r.issues:
                last_issues = r.issues
                last_recs   = r.recommendations
                break

        issues_html = "".join(f"<li>{i}</li>" for i in last_issues) or "<li>Tidak ada masalah terdeteksi</li>"
        recs_html   = "".join(f"<li>{r}</li>" for r in last_recs)   or "<li>—</li>"

        frame_rows = "".join(
            f"<tr><td>{r.frame_count}</td><td style='color:{LABEL_COLOR.get(r.label, '#000')}'>" \
            f"{LABEL_ICON.get(r.label, '?')} {r.label}</td>" \
            f"<td>{r.confidence:.1%}</td><td>{r.processing_time_ms:.1f} ms</td></tr>"
            for r in result.results
        )
        html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spray Nozzle Report</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #f5f6fa; color: #2d3436; }}
  .card {{ background: #fff; border-radius: 12px; padding: 24px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  h1 {{ margin: 0 0 4px; font-size: 1.4rem; }}
  .subtitle {{ color: #636e72; font-size: .9rem; margin-bottom: 20px; }}
  .status-badge {{ display: inline-block; padding: 10px 24px; border-radius: 50px;
                   background: {color}; color: #fff; font-size: 1.5rem; font-weight: 700;
                   letter-spacing: .5px; }}
  .meta {{ display: flex; gap: 32px; margin-top: 16px; flex-wrap: wrap; }}
  .meta-item {{ text-align: center; }}
  .meta-item .val {{ font-size: 1.6rem; font-weight: 700; color: {color}; }}
  .meta-item .lbl {{ font-size: .75rem; color: #b2bec3; text-transform: uppercase; letter-spacing: .5px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #f0f0f0; font-size: .9rem; }}
  th {{ background: #f8f9fa; font-weight: 600; color: #636e72; }}
  h3 {{ margin: 0 0 14px; font-size: 1rem; color: #2d3436; }}
  ul {{ margin: 0; padding-left: 20px; line-height: 1.8; }}
  .section-title {{ font-size: .75rem; text-transform: uppercase; letter-spacing: 1px;
                    color: #b2bec3; margin-bottom: 10px; }}
  .footer {{ text-align: center; color: #b2bec3; font-size: .8rem; margin-top: 30px; }}
</style>
</head>
<body>

<div class="card">
  <h1>🔍 Fuel Spray Nozzle Analysis Report</h1>
  <div class="subtitle">
    Input: {result.input_path} &nbsp;|&nbsp;
    {datetime.datetime.now().strftime('%d %B %Y, %H:%M:%S')}
  </div>
  <div class="status-badge">{icon} {result.final_label}</div>
  <div class="meta">
    <div class="meta-item">
      <div class="val">{result.final_confidence:.0%}</div>
      <div class="lbl">Confidence</div>
    </div>
    <div class="meta-item">
      <div class="val">{len(result.results)}</div>
      <div class="lbl">Frames</div>
    </div>
    <div class="meta-item">
      <div class="val">{result.total_time_s:.2f}s</div>
      <div class="lbl">Processing Time</div>
    </div>
  </div>
</div>

<div class="card">
  {avg_section}
</div>

<div class="card">
  <h3>Masalah Terdeteksi</h3>
  <ul>{issues_html}</ul>
  <br>
  <h3>Rekomendasi</h3>
  <ul>{recs_html}</ul>
</div>

<div class="card">
  <h3>Detail Per Frame</h3>
  <table>
    <tr><th>Frame</th><th>Status</th><th>Confidence</th><th>Waktu Proses</th></tr>
    {frame_rows}
  </table>
</div>

<div class="footer">Generated by Fuel Spray CV Pipeline</div>

</body>
</html>"""

        path.write_text(html, encoding="utf-8")
        return path
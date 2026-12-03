from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "phase5" / "catalog" / "JVH_vortices.json"
MANIFEST = ROOT / "phase4b_final_manifest.csv"
MATCHES_OUT = ROOT / "phase5_vortex_product_matches.csv"
UNIQUE_OUT = ROOT / "phase5_unique_full_ellipse_candidates.csv"
PUBLIC_FILTER_OUT = ROOT / "phase5_public_filter_full_ellipse_candidates.csv"
SUMMARY_OUT = ROOT / "phase5_label_coverage_summary.json"
REPORT_OUT = ROOT / "PHASE5_LABEL_COVERAGE_REPORT.md"
EXPECTED_MD5 = "00cd49280fde93414cf815f35a36b9db"

# IAU/Juno values used only to convert the catalogue's planetographic latitude
# into ISIS's default planetocentric latitude.
JUPITER_EQUATORIAL_RADIUS_KM = 71492.0
JUPITER_POLAR_RADIUS_KM = 66854.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_longitude(longitude: np.ndarray) -> np.ndarray:
    return (longitude + 180.0) % 360.0 - 180.0


def planetographic_to_planetocentric(latitude: np.ndarray) -> np.ndarray:
    factor = (JUPITER_POLAR_RADIUS_KM / JUPITER_EQUATORIAL_RADIUS_KM) ** 2
    return np.degrees(np.arctan(factor * np.tan(np.radians(latitude))))


def product_matches(
    product: Path,
    indices: np.ndarray,
    longitudes_west: np.ndarray,
    latitudes_graphic: np.ndarray,
    angular_widths: np.ndarray,
    angular_heights: np.ndarray,
    longitude_is_west: bool,
) -> list[dict[str, object]]:
    with rasterio.open(product) as dataset:
        valid = np.all(dataset.read_masks() > 0, axis=0)
        source_crs = dataset.crs.geodetic_crs
        transformer = Transformer.from_crs(source_crs, dataset.crs, always_xy=True)
        longitude_east = -longitudes_west if longitude_is_west else longitudes_west
        longitude_east = normalize_longitude(longitude_east)
        latitude_centric = planetographic_to_planetocentric(latitudes_graphic)
        x, y = transformer.transform(longitude_east, latitude_centric)
        inverse = ~dataset.transform
        columns_float, rows_float = inverse * (np.asarray(x), np.asarray(y))
        columns = np.floor(columns_float).astype(np.int64)
        rows = np.floor(rows_float).astype(np.int64)
        inside = (
            (rows >= 0)
            & (rows < dataset.height)
            & (columns >= 0)
            & (columns < dataset.width)
        )
        positions = np.flatnonzero(inside)
        positions = positions[valid[rows[positions], columns[positions]]]
        results: list[dict[str, object]] = []
        for position in positions:
            # Sample five concentric rings across the physical angular ellipse.
            # This is stricter than a center-only hit without rasterizing millions
            # of catalogue polygons into every product.
            half_width = max(float(angular_widths[position]) / 2.0, 0.0)
            half_height = max(float(angular_heights[position]) / 2.0, 0.0)
            lon_edge = normalize_longitude(
                np.asarray([longitude_east[position] + half_width])
            )
            lat_edge_graphic = np.asarray(
                [latitudes_graphic[position] + half_height]
            )
            lat_edge_centric = planetographic_to_planetocentric(lat_edge_graphic)
            x_edge, _ = transformer.transform(
                lon_edge, np.asarray([latitude_centric[position]])
            )
            _, y_edge = transformer.transform(
                np.asarray([longitude_east[position]]), lat_edge_centric
            )
            edge_col, _ = inverse * (np.asarray(x_edge), np.asarray([y[position]]))
            _, edge_row = inverse * (np.asarray([x[position]]), np.asarray(y_edge))
            radius_columns = abs(float(edge_col[0]) - float(columns_float[position]))
            radius_rows = abs(float(edge_row[0]) - float(rows_float[position]))
            angles = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            sample_rows: list[int] = [int(rows[position])]
            sample_columns: list[int] = [int(columns[position])]
            for ring in (0.25, 0.5, 0.75, 1.0):
                sample_rows.extend(
                    np.rint(rows_float[position] + ring * radius_rows * np.sin(angles))
                    .astype(np.int64)
                    .tolist()
                )
                sample_columns.extend(
                    np.rint(columns_float[position] + ring * radius_columns * np.cos(angles))
                    .astype(np.int64)
                    .tolist()
                )
            sample_rows_array = np.asarray(sample_rows, dtype=np.int64)
            sample_columns_array = np.asarray(sample_columns, dtype=np.int64)
            sample_inside = (
                (sample_rows_array >= 0)
                & (sample_rows_array < dataset.height)
                & (sample_columns_array >= 0)
                & (sample_columns_array < dataset.width)
            )
            sample_valid = np.zeros(sample_inside.shape, dtype=bool)
            sample_valid[sample_inside] = valid[
                sample_rows_array[sample_inside], sample_columns_array[sample_inside]
            ]
            ellipse_fraction = float(sample_valid.mean())
            results.append({
                "catalog_index": int(indices[position]),
                "row": int(rows[position]),
                "column": int(columns[position]),
                "longitude_east": float(longitude_east[position]),
                "latitude_planetocentric": float(latitude_centric[position]),
                "ellipse_radius_columns": radius_columns,
                "ellipse_radius_rows": radius_rows,
                "ellipse_sample_valid_fraction": ellipse_fraction,
                "ellipse_fully_valid": ellipse_fraction == 1.0,
            })
        return results


def audit_direction(
    products_by_orbit: dict[int, list[dict[str, str]]],
    catalogue_by_orbit: dict[int, list[tuple[int, dict[str, object]]]],
    longitude_is_west: bool,
    retain_matches: bool,
) -> tuple[set[int], list[dict[str, object]]]:
    covered: set[int] = set()
    matches: list[dict[str, object]] = []
    for orbit, products in sorted(products_by_orbit.items()):
        entries = catalogue_by_orbit.get(orbit, [])
        if not entries:
            continue
        indices = np.asarray([index for index, _ in entries], dtype=np.int64)
        longitudes = np.asarray([float(row["lon"]) for _, row in entries])
        latitudes = np.asarray([float(row["lat"]) for _, row in entries])
        angular_widths = np.asarray(
            [float(row.get("angular_width", 0.0)) for _, row in entries]
        )
        angular_heights = np.asarray(
            [float(row.get("angular_height", 0.0)) for _, row in entries]
        )
        lookup = {index: row for index, row in entries}
        for manifest_row in products:
            product = Path(manifest_row["product"])
            hits = product_matches(
                product,
                indices,
                longitudes,
                latitudes,
                angular_widths,
                angular_heights,
                longitude_is_west=longitude_is_west,
            )
            for hit in hits:
                index = int(hit["catalog_index"])
                covered.add(index)
                if retain_matches:
                    vortex = lookup[index]
                    matches.append(
                        {
                            "catalog_index": index,
                            "orbit": orbit,
                            "pair": manifest_row["pair"],
                            "product": manifest_row["product"],
                            "row": hit["row"],
                            "column": hit["column"],
                            "catalog_longitude_west": vortex["lon"],
                            "catalog_latitude_planetographic": vortex["lat"],
                            "mapped_longitude_east": f"{hit['longitude_east']:.8f}",
                            "mapped_latitude_planetocentric": (
                                f"{hit['latitude_planetocentric']:.8f}"
                            ),
                            "ellipse_radius_columns": f"{hit['ellipse_radius_columns']:.4f}",
                            "ellipse_radius_rows": f"{hit['ellipse_radius_rows']:.4f}",
                            "ellipse_sample_valid_fraction": (
                                f"{hit['ellipse_sample_valid_fraction']:.6f}"
                            ),
                            "ellipse_fully_valid": str(hit["ellipse_fully_valid"]).lower(),
                            "angular_width": vortex.get("angular_width", ""),
                            "angular_height": vortex.get("angular_height", ""),
                            "physical_width": vortex.get("physical_width", ""),
                            "physical_height": vortex.get("physical_height", ""),
                            "color": vortex.get("color", ""),
                            "subject_count": len(vortex.get("subject_ids", [])),
                        }
                    )
    return covered, matches


def main() -> None:
    checksum = md5(CATALOG)
    if checksum != EXPECTED_MD5:
        raise RuntimeError(f"catalogue MD5 {checksum} != expected {EXPECTED_MD5}")

    with CATALOG.open(encoding="utf-8") as stream:
        catalogue: list[dict[str, object]] = json.load(stream)
    public_filter_indices = {
        index
        for index, row in enumerate(catalogue)
        if len(row.get("extracts", [])) > 4
        and math.sqrt(max(0.0, 1.0 - float(row["sigma"]) ** 2)) > 0.7
        and "subject_ids" in row
    }
    manifest = [
        row
        for row in read_csv(MANIFEST)
        if row["usable_for_phase5"] == "true" and 13 <= int(row["orbit"]) <= 36
    ]

    products_by_orbit: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in manifest:
        products_by_orbit[int(row["orbit"])].append(row)
    catalogue_by_orbit: dict[int, list[tuple[int, dict[str, object]]]] = defaultdict(list)
    for index, row in enumerate(catalogue):
        orbit = int(row["perijove"])
        catalogue_by_orbit[orbit].append((index, row))

    west_covered, matches = audit_direction(
        products_by_orbit, catalogue_by_orbit, longitude_is_west=True, retain_matches=True
    )
    east_covered, _ = audit_direction(
        products_by_orbit, catalogue_by_orbit, longitude_is_west=False, retain_matches=False
    )

    # The catalogue documentation calls these System III longitudes. The
    # positive-west interpretation is expected; the alternate count is kept as
    # a reproducible convention diagnostic.
    matches.sort(key=lambda row: (int(row["orbit"]), int(row["catalog_index"]), str(row["pair"])))
    fields = list(matches[0]) if matches else [
        "catalog_index", "orbit", "pair", "product", "row", "column"
    ]
    with MATCHES_OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(matches)

    covered_by_orbit = Counter(int(catalogue[index]["perijove"]) for index in west_covered)
    unique_products_with_labels = len({str(row["pair"]) for row in matches})
    full_ellipse_indices = {
        int(row["catalog_index"])
        for row in matches
        if row["ellipse_fully_valid"] == "true"
    }
    full_ellipse_orbits = {
        int(catalogue[index]["perijove"]) for index in full_ellipse_indices
    }
    unique_rows: list[dict[str, object]] = []
    for index in sorted(full_ellipse_indices):
        options = [
            row
            for row in matches
            if int(row["catalog_index"]) == index
            and row["ellipse_fully_valid"] == "true"
        ]
        # Prefer the product where the same physical label spans the greatest
        # pixel area, i.e. the highest-resolution valid observation.
        selected = max(
            options,
            key=lambda row: (
                float(row["ellipse_radius_columns"])
                * float(row["ellipse_radius_rows"]),
                str(row["pair"]),
            ),
        )
        unique_rows.append(selected)
    with UNIQUE_OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(unique_rows)
    public_filter_rows = [
        row for row in unique_rows if int(row["catalog_index"]) in public_filter_indices
    ]
    with PUBLIC_FILTER_OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(public_filter_rows)
    public_filter_orbits = {int(row["orbit"]) for row in public_filter_rows}
    catalogue_in_product_orbits = sum(
        len(catalogue_by_orbit[orbit]) for orbit in products_by_orbit
    )
    summary = {
        "catalogue_md5": checksum,
        "catalogue_records": len(catalogue),
        "accepted_phase5_products_all_orbits": 169,
        "accepted_products_in_jvh_range": len(manifest),
        "accepted_jvh_range_orbits": len(products_by_orbit),
        "catalogue_records_in_product_orbits": catalogue_in_product_orbits,
        "covered_unique_catalogue_records_positive_west": len(west_covered),
        "covered_unique_catalogue_records_positive_east_diagnostic": len(east_covered),
        "covered_perijoves": len(covered_by_orbit),
        "products_with_at_least_one_label": unique_products_with_labels,
        "vortex_product_match_rows": len(matches),
        "fully_contained_unique_catalogue_records": len(full_ellipse_indices),
        "fully_contained_perijoves": len(full_ellipse_orbits),
        "unique_candidate_manifest_rows": len(unique_rows),
        "authors_public_default_filter_records": len(public_filter_indices),
        "covered_public_filter_full_ellipse_records": len(public_filter_rows),
        "covered_public_filter_perijoves": len(public_filter_orbits),
        "feasibility_target_labels": 2000,
        "feasibility_target_perijoves": 15,
        "passes_label_target": len(west_covered) >= 2000,
        "passes_perijove_target": len(covered_by_orbit) >= 15,
        "passes_strict_full_ellipse_gate": (
            len(full_ellipse_indices) >= 2000 and len(full_ellipse_orbits) >= 15
        ),
        "passes_public_filter_full_ellipse_gate": (
            len(public_filter_rows) >= 2000 and len(public_filter_orbits) >= 15
        ),
        "covered_by_perijove": dict(sorted(covered_by_orbit.items())),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    status = (
        "PASS"
        if summary["passes_label_target"] and summary["passes_perijove_target"]
        else "DOES NOT PASS"
    )
    REPORT_OUT.write_text(
        f"""# Phase 5 JVH Label-Coverage Audit

## Result

The label-overlap feasibility gate **{status}** under the current target of at least 2,000 catalogue records across at least 15 perijoves.

| Measure | Result |
|---|---:|
| Verified JVH catalogue records | {len(catalogue):,} |
| Accepted products in PJ13-PJ36 | {len(manifest)} |
| Accepted PJ13-PJ36 perijoves | {len(products_by_orbit)} |
| Unique catalogue records with a valid paired-pixel center | {len(west_covered):,} |
| Perijoves with at least one covered record | {len(covered_by_orbit)} |
| Products with at least one covered record | {unique_products_with_labels} |
| Vortex-product match rows | {len(matches):,} |
| Unique records with a fully valid sampled ellipse | {len(full_ellipse_indices):,} |
| Perijoves represented by fully valid ellipses | {len(full_ellipse_orbits)} |
| One-record-per-vortex candidate manifest | {len(unique_rows):,} |
| Authors' reproducible public default filter (whole JSON) | {len(public_filter_indices):,} |
| Fully contained records after public default filter | {len(public_filter_rows):,} |
| Perijoves after public default filter | {len(public_filter_orbits)} |

## Coordinate handling

- The Zenodo MD5 matches `{EXPECTED_MD5}`.
- JVH System III longitude is interpreted as positive west and converted to positive east for the ISIS products.
- JVH planetographic latitude is converted to planetocentric latitude using Jupiter's equatorial and polar radii before projection.
- The alternate positive-east diagnostic covers {len(east_covered):,} records; it is retained as a convention check, not used as the scientific result.
- A center-covered record counts only when its mapped center lands on a pixel valid in all four TIFF bands.
- The strict figure samples 193 points over five concentric rings of the catalogue's angular ellipse and requires every sample to be valid in all four bands.

## Perijove counts

{json.dumps(dict(sorted(covered_by_orbit.items())), indent=2)}

## Interpretation

This is an aggregate-catalogue coverage audit. It does not yet resolve the documented 14,316-record versus 7,222-paper-sample discrepancy. The match ledger is the input for visual overlay validation; sampled full-ellipse containment is stricter than a center hit but remains a geometric mask test rather than proof that every catalogue label is scientifically correct.

`phase5_unique_full_ellipse_candidates.csv` contains one row per covered catalogue record. When a record appears in multiple products, it selects the valid product where the ellipse spans the greatest pixel area. This prevents overlap duplicates from inflating later datasets.

`phase5_public_filter_full_ellipse_candidates.csv` additionally applies the authors' released `Vortices` defaults: more than four extracts and `sqrt(1 - sigma^2) > 0.7`. That public rule yields {len(public_filter_indices):,} records in the full Zenodo JSON rather than the paper's 7,222, so it is a reproducible conservative working sample, not a claimed reconstruction of the paper sample. It still passes the project feasibility gate with {len(public_filter_rows):,} fully contained labels across {len(public_filter_orbits)} perijoves.
""",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

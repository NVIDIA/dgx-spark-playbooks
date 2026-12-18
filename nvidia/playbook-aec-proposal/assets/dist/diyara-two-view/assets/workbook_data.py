"""Three sheets shared by the live Calc session and the issued workbook."""
NAMES = ("Project Program", "Floor Register", "Unit Mix")


def program_rows(program):
    metrics = program["metrics"]
    site = program["brief"]["site"]
    return [
        ("Project", program["brief"]["title"]), ("Issue", program["brief"]["revision"]),
        ("Site area (ft²)", metrics["site_sf"]), ("Project height cap (ft)", site["project_height_cap_ft"]),
        ("Tower A top (ft)", metrics["tower_tops_ft"]["A"]), ("Tower B top (ft)", metrics["tower_tops_ft"]["B"]),
        ("Podium top (ft)", metrics["podium_top_ft"]), ("Unique storeys", metrics["unique_storeys"]),
        ("Above-grade area (ft²)", metrics["above_grade_sf"]), ("Below-grade area (ft²)", metrics["below_grade_sf"]),
        ("Total area (ft²)", metrics["total_enclosed_sf"]), ("Homes", metrics["units"]),
    ]


def unit_rows(program):
    return [(item["type"], item["count"], item["net_sf"], item["count"] * item["net_sf"])
            for item in program["brief"]["unit_mix"]]


def totals(floors):
    return (sum(r["area_sf"] for r in floors), sum(r["units"] for r in floors),
            sum(r["area_sf"] for r in floors if r["counted"]), sum(r["area_sf"] for r in floors if not r["counted"]))

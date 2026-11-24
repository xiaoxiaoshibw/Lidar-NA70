"""Synthetic exterior building geometry and separate façade guides."""

import numpy as np


def building_boxes(buildings, plane):
    """Return lower and upper XYZ corners, with bases beneath the sloping ground."""
    x_slope, y_slope, intercept = plane
    for building in buildings:
        xmin, xmax, ymin, ymax = building["xy_m"]
        base = min(x * x_slope + y * y_slope + intercept
                   for x in (xmin, xmax) for y in (ymin, ymax))
        roof = building["roof_z_m"]
        if not xmin < xmax or not ymin < ymax or not base < roof:
            raise ValueError(f"Invalid building dimensions for {building['name']}")
        yield np.array([xmin, ymin, base]), np.array([xmax, ymax, roof])


def building_faces(buildings, plane):
    """Yield four exterior walls and one roof for each configured footprint."""
    for lower, upper in building_boxes(buildings, plane):
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            for side, corner in enumerate((lower, upper)):
                if axis == 2 and side == 0:
                    continue
                yield axis, corner[axis], other, lower[other], upper[other], side


def building_guides(buildings, plane):
    """Draw floor bands, mullions and roof lines as schematic geometry."""
    paths = []
    for building, (lower, upper) in zip(buildings, building_boxes(buildings, plane)):
        style = building.get("style", "slab")
        color = building.get("guide_color", "#88a7b3")
        floor_step = building["floor_step_m"]
        bay_step = building.get("bay_step_m", 4.5)
        if style not in {"slab", "glass", "balcony"} or not (floor_step > 0 and bay_step > 0):
            raise ValueError(f"Invalid façade schema for {building['name']}")

        def path(points, normal):
            paths.append({"kind": "path", "group": "building", "points": points,
                          "color": color, "normal": normal})

        for axis in (0, 1):
            along = 1 - axis
            start, end = lower[along], upper[along]
            for side, corner in enumerate((lower, upper)):
                # Give sketch lines a small outward offset from the shaded face.
                wall = corner[axis] + (2 * side - 1) * 0.035
                normal = [0, 0, 0]
                normal[axis] = 2 * side - 1

                def xyz(u, z):
                    return [wall, u, z] if axis == 0 else [u, wall, z]

                floors = np.arange(lower[2] + floor_step, upper[2] - 0.4, floor_step)
                for z in floors:
                    path([xyz(start, z), xyz(end, z)], normal)
                    if style == "balcony":
                        path([xyz(start + 0.4, z + 0.38), xyz(end - 0.4, z + 0.38)], normal)

                bays = max(1, round((end - start) / bay_step))
                for u in np.linspace(start, end, bays + 1)[1:-1]:
                    if style == "slab":
                        # Individually recessed-looking window bays between thick floor bands.
                        for z in floors:
                            path([xyz(u, z - floor_step * 0.75), xyz(u, z - floor_step * 0.15)], normal)
                    else:
                        path([xyz(u, lower[2] + 0.65), xyz(u, upper[2] - 0.4)], normal)

        inset = min(0.7, np.min(upper[:2] - lower[:2]) / 4)
        x0, y0 = lower[:2] + inset
        x1, y1 = upper[:2] - inset
        top = upper[2] + 0.035
        path([[x0, y0, top], [x1, y0, top], [x1, y1, top], [x0, y1, top], [x0, y0, top]], [0, 0, 1])
    return paths

"""Projection coordinates in metres on the WGS 84 ellipsoid."""

import math

import numpy as np


GEOGRAPHIC = "geographic"
EQUAL_AREA = "equal-area"
EQUAL_AREA_CRS = "EPSG:6933"
EQUAL_EARTH = "equal-earth"
LAMBERT_AZIMUTHAL = "lambert-azimuthal"

_SEMI_MAJOR_METRES = 6_378_137
_FLATTENING = 1 / 298.257223563
_ECCENTRICITY_SQUARED = _FLATTENING * (2 - _FLATTENING)
_ECCENTRICITY = math.sqrt(_ECCENTRICITY_SQUARED)


def authalic_q(latitude):
    """Ellipsoid area between the equator and a parallel, per radian of longitude and a²/2."""
    sine = np.sin(np.deg2rad(latitude))
    return (1 - _ECCENTRICITY_SQUARED) * (
        sine / (1 - _ECCENTRICITY_SQUARED * sine**2)
        + np.arctanh(_ECCENTRICITY * sine) / _ECCENTRICITY
    )


_CYLINDRICAL_SCALE = math.cos(math.radians(30)) / math.sqrt(1 - _ECCENTRICITY_SQUARED / 4)


def equal_area_northing(latitude):
    return _SEMI_MAJOR_METRES * authalic_q(latitude) / (2 * _CYLINDRICAL_SCALE)


def equal_area_bounds(bounds):
    west, south, east, north = bounds
    metres_per_degree = _SEMI_MAJOR_METRES * _CYLINDRICAL_SCALE * math.pi / 180
    return (west * metres_per_degree, float(equal_area_northing(south)),
            east * metres_per_degree, float(equal_area_northing(north)))


# Šavrič, Patterson & Jenny, https://doi.org/10.1080/13658816.2018.1504949.
_A1, _A2, _A3, _A4 = 1.340264, -0.081106, 0.000893, 0.003796
_SIN_60 = math.sqrt(3) / 2
_POLAR_Q = float(authalic_q(90))
_AUTHALIC_RADIUS = _SEMI_MAJOR_METRES * math.sqrt(_POLAR_Q / 2)


def _geodetic_latitude(sine_beta):
    q = _POLAR_Q * np.clip(sine_beta, -1, 1)
    latitude = np.arcsin(np.clip(sine_beta, -1, 1))
    for _ in range(4):
        sine = np.sin(latitude)
        derivative = (2 * (1 - _ECCENTRICITY_SQUARED) * np.cos(latitude)
                      / (1 - _ECCENTRICITY_SQUARED * sine**2)**2)
        latitude += (q - authalic_q(np.rad2deg(latitude))) / derivative
    return np.rad2deg(latitude)


class LambertAzimuthal:
    """A Lambert Azimuthal Equal Area frame on the WGS 84 ellipsoid."""

    def __init__(self, longitude, latitude, half_size=None):
        self.meridian = longitude
        self.latitude = latitude
        # EPSG method 9820. The axis factor gives true local scale on the ellipsoid.
        self.sin_beta = float(authalic_q(latitude)) / _POLAR_Q
        beta = math.asin(self.sin_beta)
        self.cos_beta = math.cos(beta)
        phi = math.radians(latitude)
        m = math.cos(phi) / math.sqrt(1 - _ECCENTRICITY_SQUARED * math.sin(phi)**2)
        self.axis_factor = _SEMI_MAJOR_METRES * m / (_AUTHALIC_RADIUS * self.cos_beta)
        if half_size is not None:
            self._set_bounds((-half_size, -half_size, half_size, half_size))

    @classmethod
    def for_crop(cls, bounds, *, width=None, pixel_size=None):
        """Frame a geographic crop with square projected pixels."""
        west, south, east, north = bounds
        frame = cls((west + east) / 2, (south + north) / 2)
        if east - west >= 360 - 1e-6 and south <= -frame.latitude <= north:
            raise ValueError("the crop includes the antipode of its Lambert Azimuthal centre")
        # The projected extrema lie on the boundary of the geographic rectangle.
        xs = np.linspace(west, east, 4097)
        ys = np.linspace(south, north, 4097)
        longitude = np.stack((xs, xs, np.full_like(ys, west), np.full_like(ys, east)))
        latitude = np.stack((np.full_like(xs, south), np.full_like(xs, north), ys, ys))
        x, y = frame.project(longitude, authalic_q(latitude))
        left, bottom, right, top = float(x.min()), float(y.min()), float(x.max()), float(y.max())
        if pixel_size is not None:
            left, bottom = (math.floor(edge / pixel_size) * pixel_size for edge in (left, bottom))
            right, top = (math.ceil(edge / pixel_size) * pixel_size for edge in (right, top))
            width = (right - left) // pixel_size
        else:
            pitch = (right - left) / width
            height = math.ceil((top - bottom) / pitch)
            padding = (height * pitch - (top - bottom)) / 2
            bottom, top = bottom - padding, top + padding
        frame._set_bounds((left, bottom, right, top))
        return frame, width

    def _set_bounds(self, bounds):
        self.bounds = bounds
        left, bottom, right, top = bounds
        # Enclose all corners in an authalic circle to bound the source search.
        radius = math.hypot(max(-left, right) / self.axis_factor, max(-bottom, top) * self.axis_factor)
        if not radius < 2 * _AUTHALIC_RADIUS:
            raise ValueError("the crop is too large to fit inside a rectangular Lambert Azimuthal frame")
        beta = math.asin(self.sin_beta)
        angle = 2 * math.asin(radius / (2 * _AUTHALIC_RADIUS))
        self._frame_angle = angle
        south = max(-math.pi / 2, beta - angle)
        north = min(math.pi / 2, beta + angle)
        if north == math.pi / 2 or south == -math.pi / 2:
            self.max_longitude_delta = 180
        else:
            self.max_longitude_delta = math.degrees(math.asin(math.sin(angle) / self.cos_beta))
        self.geographic_bounds = (self.meridian - self.max_longitude_delta,
                                  -90 if south == -math.pi / 2 else float(_geodetic_latitude(math.sin(south))),
                                  self.meridian + self.max_longitude_delta,
                                  90 if north == math.pi / 2 else float(_geodetic_latitude(math.sin(north))))

    def project(self, longitude, q):
        """Project longitude and the equal-area latitude coordinate authalic_q(latitude)."""
        delta = np.deg2rad(longitude - self.meridian)
        sin_beta = q / _POLAR_Q
        cos_beta = np.sqrt(np.maximum(1 - sin_beta**2, 0))
        cos_delta = np.cos(delta)
        scale = _AUTHALIC_RADIUS * np.sqrt(2 / (1 + self.sin_beta * sin_beta
                                                 + self.cos_beta * cos_beta * cos_delta))
        x = scale * self.axis_factor * cos_beta * np.sin(delta)
        y = scale / self.axis_factor * (self.cos_beta * sin_beta - self.sin_beta * cos_beta * cos_delta)
        return x, y

    def source_cell_spacing(self, latitude_edges_q, longitude_step):
        """Estimate the largest projected source-cell side length in metres."""
        beta = np.arcsin(np.clip(latitude_edges_q / _POLAR_Q, -1, 1))
        latitude_step = float(np.max(-np.diff(beta)))
        closest_to_equator = max(0, float(beta[-1]), -float(beta[0]))
        east_west_step = math.cos(closest_to_equator) * longitude_step
        axis_stretch = max(self.axis_factor, 1 / self.axis_factor)
        max_scale = axis_stretch / math.cos(self._frame_angle / 2)
        return _AUTHALIC_RADIUS * max(latitude_step, east_west_step) * max_scale

    def cell_radius(self, x, y, upper_q, lower_q, longitude_step):
        """Bound the projected distance from the cell centre to any point in the cell."""
        upper_beta = np.arcsin(np.clip(upper_q / _POLAR_Q, -1, 1))
        lower_beta = np.arcsin(np.clip(lower_q / _POLAR_Q, -1, 1))
        mid_beta = np.arcsin(np.clip((upper_q + lower_q) / (2 * _POLAR_Q), -1, 1))
        latitude_radius = np.maximum(upper_beta - mid_beta, mid_beta - lower_beta)
        closest_to_equator = np.maximum(0, np.maximum(lower_beta, -upper_beta))
        # A straight path in longitude and authalic latitude bounds the great-circle distance.
        angular_radius = np.hypot(latitude_radius, np.cos(closest_to_equator) * longitude_step / 2)

        # The largest local scale of spherical LAEA is 1/cos(angle/2), then the
        # ellipsoidal axis scaling can stretch lengths by at most this factor.
        axis_stretch = max(self.axis_factor, 1 / self.axis_factor)
        spherical_radius = np.hypot(x / self.axis_factor, y * self.axis_factor)
        half_angle = np.arcsin(np.minimum(spherical_radius / (2 * _AUTHALIC_RADIUS), 1)) + angular_radius / 2
        max_scale = axis_stretch / np.cos(np.minimum(half_angle, math.pi / 2))
        return _AUTHALIC_RADIUS * angular_radius * max_scale + 1e-6  # Allow for floating-point error.

    def inverse(self, x, y):
        x = x / self.axis_factor
        y = y * self.axis_factor
        radius_squared = (x*x + y*y) / (4 * _AUTHALIC_RADIUS**2)
        cos_angle = 1 - 2 * radius_squared
        sin_over_radius = np.sqrt(1 - radius_squared) / _AUTHALIC_RADIUS
        sin_beta = cos_angle * self.sin_beta + y * sin_over_radius * self.cos_beta
        longitude = self.meridian + np.rad2deg(np.arctan2(x * sin_over_radius,
                                 cos_angle * self.cos_beta - y * sin_over_radius * self.sin_beta))
        return longitude, _geodetic_latitude(sin_beta)

    def metadata(self):
        return {
            "crs": (f"+proj=laea +lon_0={self.meridian:.16g} +lat_0={self.latitude:.16g} "
                    "+datum=WGS84 +units=m +type=crs"),
            "centralMeridian": self.meridian,
            "centreLatitude": self.latitude,
            "projectedBounds": self.bounds,
        }


def _equal_earth_y(theta):
    square = theta**2
    return _AUTHALIC_RADIUS * theta * (_A1 + _A2 * square + square**3 * (_A3 + _A4 * square))


def _equal_earth_dy(theta):
    square = theta**2
    return _AUTHALIC_RADIUS * (_A1 + 3 * _A2 * square + square**3 * (7 * _A3 + 9 * _A4 * square))


def equal_earth_parallel(latitude):
    """Return northing and metres per degree of longitude along the parallel."""
    theta = np.arcsin(_SIN_60 * authalic_q(latitude) / _POLAR_Q)
    return _equal_earth_y(theta), _equal_earth_scale(theta)


def _equal_earth_scale(theta):
    return _AUTHALIC_RADIUS**2 * (math.pi / 180) * np.cos(theta) / (_SIN_60 * _equal_earth_dy(theta))


def equal_earth_bands(latitude_edges):
    """Return southward edges, mean horizontal scales and area weights for two bands per row."""
    q = authalic_q(latitude_edges)
    edges = -_equal_earth_y(np.arcsin(_SIN_60 * q / _POLAR_Q))
    area_weights = q[:-1] - q[1:]
    # Width × height equals the exact area per degree of longitude in each band.
    scale = (_SEMI_MAJOR_METRES**2 * math.pi / 360) * area_weights / np.diff(edges)
    row_weights = area_weights.reshape(-1, 2)
    return edges, scale, (row_weights / row_weights.sum(axis=1, keepdims=True)).ravel()


class EqualEarth:
    def __init__(self, geographic_bounds, *, world=False):
        west, south, east, north = geographic_bounds
        # Retain the raster seam for a world map. Centre regional maps on their slice.
        self.meridian = (west + east) / 2
        globe = world and math.isclose(east - west, 360, abs_tol=0.0001)
        if globe:
            south, north = -90, 90
        near_equator = max(south, 0) if north >= 0 else north
        _, widest_scale = equal_earth_parallel(near_equator)
        y_south, scale_south = equal_earth_parallel(south)
        y_north, scale_north = equal_earth_parallel(north)
        half_width = 180 if globe else (east - west) / 2
        half_width = float(half_width * widest_scale)
        self.bounds = (-half_width, float(y_south), half_width, float(y_north))
        self.max_longitude_delta = min(180, half_width / min(float(scale_south), float(scale_north)))

    def metadata(self):
        return {
            "crs": f"+proj=eqearth +lon_0={self.meridian:.16g} +datum=WGS84 +units=m +type=crs",
            "centralMeridian": self.meridian,
            "projectedBounds": self.bounds,
        }

    def outside(self, width, height):
        west, south, east, north = self.bounds
        ys = np.linspace(north, south, height + 1)
        xs = np.linspace(west, east, width + 1)
        # Within each output row, choose the widest point of the curved outline.
        nearest_y = np.maximum(ys[1:], 0) + np.minimum(ys[:-1], 0)
        theta = nearest_y / (_AUTHALIC_RADIUS * _A1)
        for _ in range(5):
            theta -= (_equal_earth_y(theta) - nearest_y) / _equal_earth_dy(theta)
        half_width = 180 * _equal_earth_scale(theta)
        nearest_x = np.maximum(xs[:-1], 0) - np.minimum(xs[1:], 0)
        return nearest_x[None, :] >= half_width[:, None]

"""Recover native 3×3 GRD power across COG seams without imputing missing pixels."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_current_grd_support"))
from raster_fast import (
    FastGRD, GEOMETRY_BATCH, Interval, WORKERS, fetch_range, inverse_utm, ordinary_file,
    planned_prefix,
)

STENCIL = np.array([(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)])


def ground_pixels(reader, points):
    xy = points.reshape(-1, 2)
    parts = []
    for start in range(0, len(xy), GEOMETRY_BATCH):
        batch = xy[start:start + GEOMETRY_BATCH]
        real = np.flatnonzero(np.isfinite(batch).all(axis=1))
        rr = reader.geometry.pixel(inverse_utm(batch[real], reader.zone))
        good = np.isfinite(rr).all(axis=1)
        y, x = np.rint(rr[good]).astype(int).T
        usable = (y >= 3) & (y < reader.height - 3) & (x >= 3) & (x < reader.width - 3)
        parts.append(np.column_stack((start + real[good][usable], y[usable], x[usable])))
    return np.concatenate(parts) if parts else np.empty((0, 3), dtype=int)


def by_tile(reader, ids, rows, cols):
    tile = (rows // reader.tile_height) * reader.tile_cols + cols // reader.tile_width
    order = np.argsort(tile, kind="stable")
    keys = tile[order]
    fields = np.column_stack((ids[order], rows[order] % reader.tile_height,
                              cols[order] % reader.tile_width))
    edges = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, len(keys)]
    return {int(keys[a]): fields[a:b] for a, b in zip(edges[:-1], edges[1:], strict=True) if a != b}


def tile_db(raw, row, col):
    """Preserve the established float32 filter and center-valid rule inside each tile."""
    value = raw.astype(np.float32)
    mean_square = uniform_filter(value ** 2, 3, mode="nearest")[row, col]
    center = value[row, col]
    power = 10 * np.log10(np.maximum(mean_square, 1))
    power[(center == 0) | (mean_square <= 0)] = np.nan
    return power, center == 0


def seam_db(pixels, seen):
    """A cross-block stencil is valid only when all nine observed DN are nonzero."""
    complete = seen.all(axis=1)
    center_zero = complete & (pixels[:, 4] == 0)
    other_zero = complete & ~center_zero & (pixels == 0).any(axis=1)
    supported = complete & ~center_zero & ~other_zero
    db = np.full(len(pixels), np.nan, dtype=np.float32)
    if supported.any():
        v = pixels[supported].astype(np.float32).reshape(-1, 3, 3) ** 2
        mean_square = uniform_filter(v, (1, 3, 3), mode="nearest")[:, 1, 1]
        db[supported] = 10 * np.log10(np.maximum(mean_square, 1))
    return db, int((~complete).sum()), int(center_zero.sum()), int(other_zero.sum())


class HaloGRD(FastGRD):
    """One sampling call per image, using a shared manifest for all three guards."""

    def decoded_tiles(self, keys):
        local, missing, empty = [], [], 0
        for index in keys:
            size = self.page.databytecounts[index]
            if size <= 0:
                empty += 1
                continue
            file = ordinary_file(self.folder / f"{index}.deflate")
            if file is None:
                missing.append(Interval(index, self.page.dataoffsets[index], size))
            else:
                local.append((index, file, size))
        initial = self.network_bytes
        network = planned_prefix(missing, self.max_network_bytes - initial) if self.fetch else []
        declared = sum(span.size for span in network)
        assert initial + declared <= self.max_network_bytes
        for index, path, size in local:
            encoded = path.read_bytes()
            if len(encoded) != size:
                raise ValueError("Invalid cached compressed tile length")
            raw = self.page.decode(encoded, index)[0][0, :, :, 0]
            self.local_tiles += 1
            yield index, raw
        if network:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for start in range(0, len(network), WORKERS):
                    batch = network[start:start + WORKERS]
                    jobs = [pool.submit(fetch_range, self.measurement, span) for span in batch]
                    for span, job in zip(batch, jobs, strict=True):
                        encoded, count = job.result()
                        self.network_bytes += count
                        if encoded is None:
                            self.network_failures += 1
                            continue
                        raw = self.page.decode(encoded, span.tile)[0][0, :, :, 0]
                        self.network_tiles += 1
                        yield span.tile, raw
        assert self.network_bytes <= initial + declared
        self.receipt = dict(required_tiles=len(keys), empty_declared_tiles=empty,
                            local_tiles=self.local_tiles, missing_tiles=len(missing),
                            network_requested_tiles=len(network), network_tiles=self.network_tiles,
                            network_failures=self.network_failures, network_bytes=self.network_bytes,
                            metadata_network_bytes=initial, requested_tile_bytes=declared,
                            missing_declared_bytes=sum(span.size for span in missing),
                            unrequested_missing_tiles=len(missing) - len(network))

    def sample(self, east_north):
        points = np.asarray(east_north, dtype=float)
        if points.ndim == 0 or points.shape[-1] != 2:
            raise ValueError("Pass a last dimension of [easting, northing]")
        if self._used:
            raise RuntimeError("Use a fresh GRD instance for a separate measurement")
        self._used = True
        count = points.size // 2
        ids, rows, cols = ground_pixels(self, points).T
        y, x = rows % self.tile_height, cols % self.tile_width
        same = ((y >= 1) & (y < self.tile_height - 1) &
                (x >= 1) & (x < self.tile_width - 1))
        old = ((y >= 3) & (y < self.tile_height - 3) &
               (x >= 3) & (x < self.tile_width - 3))
        interior = by_tile(self, ids[same], rows[same], cols[same])
        seam_ids = ids[~same]
        y, x = rows[~same, None] + STENCIL[:, 0], cols[~same, None] + STENCIL[:, 1]
        around = by_tile(self, np.arange(len(seam_ids) * 9), y.ravel(), x.ravel())
        keys = sorted(set(interior) | set(around))
        pixels = np.zeros((len(seam_ids), 9), dtype=np.uint16)
        seen = np.zeros(pixels.shape, dtype=bool)
        inside = np.full(count, np.nan, dtype=np.float32)
        zeros_at_center = 0
        seen_same = 0
        for index, tile in self.decoded_tiles(keys):
            if index in interior:
                idx, ty, tx = interior[index].T
                inside[idx], zero = tile_db(tile, ty, tx)
                zeros_at_center += int(zero.sum())
                seen_same += len(idx)
            if index in around:
                idx, ty, tx = around[index].T
                pixels.ravel()[idx] = tile[ty, tx]
                seen.ravel()[idx] = True

        seam, missing, center_zero, neighbor_zero = seam_db(pixels, seen)
        original, halo = np.full_like(inside, np.nan), inside.copy()
        original[ids[old]] = inside[ids[old]]
        halo[seam_ids] = seam
        old_ok, inside_ok, halo_ok = (np.isfinite(value) for value in (original, inside, halo))
        assert np.all(~old_ok | inside_ok) and np.all(~inside_ok | halo_ok)
        assert int(np.count_nonzero(halo_ok)) - int(np.count_nonzero(inside_ok)) == int(np.isfinite(seam).sum())
        self.receipt.update(
            total_points=count, finite_points=int(halo_ok.sum()),
            outer_image_eligible_points=len(ids), guard3_geometric_points=int(old.sum()),
            guard1_geometric_points=int(same.sum()), halo_geometric_points=len(ids),
            guard3_finite_points=int(old_ok.sum()), guard1_finite_points=int(inside_ok.sum()),
            halo_finite_points=int(halo_ok.sum()), seam_only_points=len(seam_ids),
            seam_missing_payload=missing, seam_center_nodata=center_zero,
            seam_neighbor_nodata=neighbor_zero, seam_valid=int(np.isfinite(seam).sum()),
            same_tile_missing_payload=int(same.sum()) - seen_same,
            same_tile_center_nodata=zeros_at_center, halo_only_tiles=len(set(around) - set(interior)))
        return tuple(out.reshape(points.shape[:-1]) for out in (original, inside, halo))

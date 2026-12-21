"""Read the ISPRS RGBIR GeoTIFF as four spectral samples, never as RGBA."""
import io
import re

import numpy as np


REFERENCE = '4_Ortho_RGBIR.zip'
BAND_SOURCE = dict(archive=REFERENCE, bands=[4, 1, 2], order=['NIR', 'Red', 'Green'])


def reference_member(tile):
    if not re.fullmatch(r'[0-9]+_[0-9]+', tile):
        raise ValueError(f'Invalid Potsdam ID: {tile}')
    return f'4_Ortho_RGBIR/top_potsdam_{tile}_RGBIR.tif'


def read_rgbir(archive, tile, geo, size):
    import tifffile

    name = reference_member(tile)
    entry = archive.getinfo(name)
    if not 0 < entry.file_size <= 512 << 20 or sum(i.filename == name for i in archive.infolist()) != 1:
        raise ValueError(f'{tile}: invalid RGBIR member')
    with io.BytesIO(archive.read(entry)) as buf, tifffile.TiffFile(buf) as raster:
        page = raster.pages[0]
        orientation = page.tags.get(274)
        if (len(raster.pages) != 1 or page.axes != 'YXS' or page.dtype != np.uint8
                or page.shape != (*size[::-1], 4) or (orientation and orientation.value != 1)):
            raise ValueError(f'{tile}: expected single uint8 RGBIR GeoTIFF in original orientation')
        for key in (33550, 33922, 34735):
            for view in ('rgb', 'irrg'):
                if not np.array_equal(page.tags[key].value, geo[view][str(key)]):
                    raise ValueError(f'{tile}: RGBIR georeferencing differs from {view} tag {key}')
        return page.asarray(maxworkers=4)


def aligned_irrg(reference, rgb, irrg, tile):
    """Validate both original products against the same four-band tile before picking bands."""
    if not np.array_equal(rgb, reference[..., :3]) or not np.array_equal(irrg[..., 0], reference[..., 3]):
        raise ValueError(f'{tile}: RGB or NIR differs from the registered RGBIR reference')
    if np.array_equal(irrg[..., 1:], reference[..., 1:3]):
        original = ['NIR', 'Green', 'Blue']
    elif np.array_equal(irrg[..., 1:], reference[..., :2]):
        original = ['NIR', 'Red', 'Green']
    else:
        raise ValueError(f'{tile}: unidentified source bands or registration mismatch')
    return np.take(reference, [3, 0, 1], axis=2), original


def provenance(tile, original):
    return dict(**BAND_SOURCE, member=reference_member(tile), original_order=original)

import struct
import unittest

import imagecodecs
from PIL import ImageCms

from meteor_align.display_color import matching_blend_profiles


def with_creation_time(profile, *values):
    return profile[:24] + struct.pack('>6H', *values) + profile[36:]


class BlendProfileCompatibilityTest(unittest.TestCase):
    def test_srgb_creation_time_only_can_differ(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        first = with_creation_time(profile, 2024, 1, 2, 10, 11, 12)
        second = with_creation_time(profile, 2025, 2, 3, 20, 21, 22)
        self.assertNotEqual(first, second)
        self.assertTrue(matching_blend_profiles(first, second))
        other_payload = second[:-1] + bytes([second[-1] ^ 1])
        self.assertFalse(matching_blend_profiles(first, other_payload))
        invalid_date = with_creation_time(second, 2025, 0, 3, 20, 21, 22)
        self.assertFalse(matching_blend_profiles(first, invalid_date))
        self.assertFalse(matching_blend_profiles(first[:-1], second[:-1]))

    def test_wide_gamut_and_missing_profiles_are_unaffected(self):
        source = imagecodecs.cms_profile('adobergb')
        dated = with_creation_time(source, 2025, 2, 3, 20, 21, 22)
        self.assertFalse(matching_blend_profiles(source, dated))
        self.assertTrue(matching_blend_profiles(source, source))
        self.assertTrue(matching_blend_profiles(None, None))
        self.assertFalse(matching_blend_profiles(source, None))

    def test_non_color_date_exception_still_requires_valid_transform_tags(self):
        good = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        broken = bytearray(good)
        tag_count = int.from_bytes(broken[128:132], 'big')
        tag_position = next(i for i in range(132, 132 + 12 * tag_count, 12)
                            if broken[i:i + 4] == b'rTRC')
        struct.pack_into('>I', broken, tag_position + 4, len(broken) + 128)
        first = with_creation_time(bytes(broken), 2024, 2, 3, 20, 21, 22)
        second = with_creation_time(bytes(broken), 2025, 2, 3, 20, 21, 22)
        self.assertFalse(matching_blend_profiles(first, second))

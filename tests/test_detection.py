import unittest
from src.detectors.helmet_detector_impl import HelmetDetector


class TestHelmetDetector(unittest.TestCase):

    def setUp(self):
        self.detector = HelmetDetector()

    def test_detect_helmet(self):
        # Test with a sample image/frame containing a helmet
        frame_with_helmet = "path/to/test/image_with_helmet.jpg"
        detections = self.detector.detect(frame_with_helmet)
        self.assertGreater(len(detections), 0, "No helmet detected in the image with a helmet.")

    def test_no_detect_helmet(self):
        # Test with a sample image/frame without a helmet
        frame_without_helmet = "path/to/test/image_without_helmet.jpg"
        detections = self.detector.detect(frame_without_helmet)
        self.assertEqual(len(detections), 0, "Helmet detected in the image without a helmet.")


if __name__ == '__main__':
    unittest.main()
import unittest
from src.detectors.helmet_detector import HelmetDetector

class TestHelmetDetector(unittest.TestCase):

    def setUp(self):
        self.detector = HelmetDetector()

    def test_detect_helmet(self):
        # Test with a sample image/frame containing a helmet
        frame_with_helmet = "path/to/test/image_with_helmet.jpg"
        detections = self.detector.detect(frame_with_helmet)
        self.assertGreater(len(detections), 0, "No helmet detected in the image with a helmet.")

    def test_no_detect_helmet(self):
        # Test with a sample image/frame without a helmet
        frame_without_helmet = "path/to/test/image_without_helmet.jpg"
        detections = self.detector.detect(frame_without_helmet)
        self.assertEqual(len(detections), 0, "Helmet detected in the image without a helmet.")

from src.detectors.helmet_detector_impl import HelmetDetector
if __name__ == '__main__':
    unittest.main()
import os, zipfile, struct, unittest
from app import read_idx_images, read_idx_labels, DATA_ZIP

class DatasetIntegrityTests(unittest.TestCase):
    def test_archive_has_valid_mnist_splits(self):
        self.assertTrue(os.path.exists(DATA_ZIP))
        with zipfile.ZipFile(DATA_ZIP) as z:
            names=z.namelist()
            def get(suffix):
                candidates=[n for n in names if n.endswith(suffix)]
                self.assertTrue(candidates, f"Missing {suffix}")
                return z.read(min(candidates,key=len))
            xtr=read_idx_images(get("train-images.idx3-ubyte"))
            ytr=read_idx_labels(get("train-labels.idx1-ubyte"))
            xte=read_idx_images(get("t10k-images.idx3-ubyte"))
            yte=read_idx_labels(get("t10k-labels.idx1-ubyte"))
        self.assertEqual(xtr.shape,(60000,28,28))
        self.assertEqual(ytr.shape,(60000,))
        self.assertEqual(xte.shape,(10000,28,28))
        self.assertEqual(yte.shape,(10000,))
        self.assertEqual(set(ytr.tolist()),set(range(10)))
        self.assertEqual(set(yte.tolist()),set(range(10)))

if __name__=="__main__": unittest.main()

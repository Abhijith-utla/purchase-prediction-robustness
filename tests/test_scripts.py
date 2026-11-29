"""Tests for the scripts added for reproduction. Synthetic data only."""
import csv, hashlib, io, os, shutil, subprocess, sys, tempfile, unittest, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")]
import get_data
import make_synthetic_data
import public_split
import replicate


def csv_bytes(n):
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow(get_data.HEADER)
    w.writerows(make_synthetic_data.rows(n, seed=1))
    return out.getvalue().encode()


class PublicSplit(unittest.TestCase):
    def test_same_bytes_as_original_split_tool(self):
        raw = csv_bytes(12330)
        with tempfile.TemporaryDirectory() as d:
            repo, vault = os.path.join(d, "repo"), os.path.join(d, "vault")
            os.makedirs(os.path.join(repo, "tools"))
            os.makedirs(vault)
            for f in ("make_split.py", "ospi_canon.py"):
                shutil.copy(os.path.join(ROOT, "tools", f), os.path.join(repo, "tools"))
            raw_path = os.path.join(d, "raw.csv")
            with open(raw_path, "wb") as f:
                f.write(raw)
            run = subprocess.run([sys.executable, os.path.join(repo, "tools/make_split.py"), "--raw", raw_path,
                                  "--repo", repo, "--vault", vault, "--synthetic"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            original = {"dev.csv": os.path.join(repo, "data/development/dev.csv"),
                        "split_manifest.csv": os.path.join(repo, "data/splits/split_manifest.csv"),
                        "test_features.csv": os.path.join(vault, "test_features.csv"),
                        "test_labels.csv": os.path.join(vault, "test_labels.csv")}
            files, info = public_split.split(raw)
            self.assertTrue(all(info["checks"].values()), info["checks"])
            for name, path in original.items():
                with open(path, "rb") as f:
                    self.assertEqual(files[name], f.read(), name)


class DataCheck(unittest.TestCase):
    def test_accepts_matching_file_and_zip(self):
        raw = csv_bytes(50)
        get_data.validate(raw, hashlib.sha256(raw).hexdigest(), n_rows=50)
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w") as z:
            z.writestr(get_data.NAME, raw)
        self.assertEqual(get_data.extract_csv(blob.getvalue()), raw)

    def test_rejects_wrong_hash_columns_and_size(self):
        raw = csv_bytes(50)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        with self.assertRaises(ValueError):
            get_data.validate(raw, "0" * 64, n_rows=50)
        with self.assertRaises(ValueError):
            get_data.validate(raw, sha(raw), n_rows=51)
        renamed = raw.replace(b"PageValues", b"PageValue", 1)
        with self.assertRaises(ValueError):
            get_data.validate(renamed, sha(renamed), n_rows=50)

    def test_recorded_hash_is_available(self):
        self.assertRegex(get_data.expected_sha(), r"^b3055ee3[0-9a-f]{56}$")


class ResultComparison(unittest.TestCase):
    def test_reports_numeric_and_text_differences(self):
        count, worst, other = replicate.compare_json({"a": [1.0, 2.0], "b": "x", "runtime_s": 1},
                                                     {"a": [1.0, 2.5], "b": "y", "runtime_s": 9})
        self.assertEqual((count, worst, other), (2, 0.5, ["/b"]))


if __name__ == "__main__":
    unittest.main()

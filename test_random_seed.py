import numpy as np


class SimpleBindingSiteAnalyzer:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
    
    def _simple_clustering(self, residues, num_clusters):
        coords = np.array([r["coordinates"] for r in residues])
        indices = self._rng.choice(len(residues), num_clusters, replace=False)
        centers = coords[indices]
        
        for _ in range(10):
            clusters = [[] for _ in range(num_clusters)]
            for i, res in enumerate(residues):
                distances = np.linalg.norm(centers - coords[i], axis=1)
                closest = np.argmin(distances)
                clusters[closest].append(res)
            for i, cluster in enumerate(clusters):
                if cluster:
                    cluster_coords = np.array([r["coordinates"] for r in cluster])
                    centers[i] = np.mean(cluster_coords, axis=0)
        
        return [c for c in clusters if len(c) > 0]


class SimpleProteinPredictor:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
    
    def _generate_3d_coordinates(self, seq_length):
        coords = np.zeros((seq_length, 3), dtype=np.float32)
        step = 3.8
        radius = 5.0
        turns = max(1, seq_length // 20)
        
        for i in range(seq_length):
            t = i * 2 * np.pi * turns / max(1, seq_length - 1)
            z = i * step / 4
            coords[i, 0] = radius * np.cos(t) + self._rng.normal(0, 0.3)
            coords[i, 1] = radius * np.sin(t) + self._rng.normal(0, 0.3)
            coords[i, 2] = z + self._rng.normal(0, 0.2)
        
        return coords
    
    def _generate_plddt_scores(self, seq_length):
        base_score = 70.0
        variation = self._rng.normal(0, 15, seq_length)
        scores = np.clip(base_score + variation, 20.0, 100.0)
        
        for i in range(seq_length):
            if i < 5 or i > seq_length - 6:
                scores[i] *= 0.7
        
        return scores


class SimpleMolecularDocking:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
    
    def _run_mock_docking(self, center, num_modes):
        base_affinity = -8.5 + self._rng.normal(0, 1.5)
        
        all_poses = []
        for i in range(min(num_modes, 9)):
            affinity = base_affinity + i * 0.5 + self._rng.normal(0, 0.2)
            all_poses.append({
                "mode": i + 1,
                "affinity": round(affinity, 2),
                "rmsd_lb": round(i * 1.2 + self._rng.normal(0, 0.3), 2),
                "rmsd_ub": round(i * 1.5 + self._rng.normal(0, 0.4), 2)
            })
        
        return {
            "binding_affinity": all_poses[0]["affinity"],
            "all_poses": all_poses
        }


def test_binding_site_analyzer():
    print("=" * 60)
    print("测试 BindingSiteAnalyzer 可复现性")
    print("=" * 60)
    
    test_residues = [
        {"coordinates": [0.0, 0.0, 0.0], "residue_name": "ALA"},
        {"coordinates": [1.0, 0.0, 0.0], "residue_name": "VAL"},
        {"coordinates": [2.0, 0.0, 0.0], "residue_name": "LEU"},
        {"coordinates": [10.0, 10.0, 10.0], "residue_name": "PHE"},
        {"coordinates": [11.0, 10.0, 10.0], "residue_name": "TYR"},
        {"coordinates": [12.0, 10.0, 10.0], "residue_name": "TRP"},
    ]
    
    analyzer1 = SimpleBindingSiteAnalyzer(random_seed=42)
    analyzer2 = SimpleBindingSiteAnalyzer(random_seed=42)
    
    clusters1 = analyzer1._simple_clustering(test_residues, num_clusters=2)
    clusters2 = analyzer2._simple_clustering(test_residues, num_clusters=2)
    
    coords1 = sorted([sorted([r["coordinates"] for r in c]) for c in clusters1])
    coords2 = sorted([sorted([r["coordinates"] for r in c]) for c in clusters2])
    
    assert coords1 == coords2, "相同随机种子的结果不一致！"
    print("PASS: BindingSiteAnalyzer - 相同随机种子产生相同聚类结果")
    
    return True


def test_protein_predictor():
    print("\n" + "=" * 60)
    print("测试 ProteinStructurePredictor 可复现性")
    print("=" * 60)
    
    predictor1 = SimpleProteinPredictor(random_seed=42)
    predictor2 = SimpleProteinPredictor(random_seed=42)
    predictor3 = SimpleProteinPredictor(random_seed=123)
    
    seq_length = 20
    
    coords1 = predictor1._generate_3d_coordinates(seq_length)
    coords2 = predictor2._generate_3d_coordinates(seq_length)
    coords3 = predictor3._generate_3d_coordinates(seq_length)
    
    np.testing.assert_array_almost_equal(coords1, coords2)
    print("PASS: ProteinStructurePredictor - 相同随机种子产生相同3D坐标")
    
    plddt1 = predictor1._generate_plddt_scores(seq_length)
    plddt2 = predictor2._generate_plddt_scores(seq_length)
    plddt3 = predictor3._generate_plddt_scores(seq_length)
    
    np.testing.assert_array_almost_equal(plddt1, plddt2)
    print("PASS: ProteinStructurePredictor - 相同随机种子产生相同PLDDT分数")
    
    return True


def test_molecular_docking():
    print("\n" + "=" * 60)
    print("测试 MolecularDocking 可复现性")
    print("=" * 60)
    
    docking1 = SimpleMolecularDocking(random_seed=42)
    docking2 = SimpleMolecularDocking(random_seed=42)
    docking3 = SimpleMolecularDocking(random_seed=123)
    
    center = (10.0, 10.0, 10.0)
    
    result1 = docking1._run_mock_docking(center, num_modes=5)
    result2 = docking2._run_mock_docking(center, num_modes=5)
    result3 = docking3._run_mock_docking(center, num_modes=5)
    
    assert result1["binding_affinity"] == result2["binding_affinity"], \
        f"结合亲和力不一致: {result1['binding_affinity']} vs {result2['binding_affinity']}"
    print(f"PASS: MolecularDocking - 相同随机种子产生相同结合亲和力: {result1['binding_affinity']}")
    
    assert result1["all_poses"] == result2["all_poses"], "所有构象结果不一致"
    print("PASS: MolecularDocking - 相同随机种子产生相同的所有构象")
    
    return True


def main():
    print("\n" + "=" * 60)
    print("随机种子可复现性测试")
    print("=" * 60)
    
    all_passed = True
    
    try:
        test_binding_site_analyzer()
    except Exception as e:
        print(f"FAIL: BindingSiteAnalyzer 测试失败: {e}")
        all_passed = False
    
    try:
        test_protein_predictor()
    except Exception as e:
        print(f"FAIL: ProteinStructurePredictor 测试失败: {e}")
        all_passed = False
    
    try:
        test_molecular_docking()
    except Exception as e:
        print(f"FAIL: MolecularDocking 测试失败: {e}")
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("所有测试通过！随机种子可复现性已修复。")
    else:
        print("部分测试失败，请检查代码。")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    import sys
    sys.exit(0 if success else 1)

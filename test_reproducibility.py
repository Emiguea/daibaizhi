import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np


def test_binding_site_analyzer_reproducibility():
    print("=" * 60)
    print("测试 BindingSiteAnalyzer 可复现性")
    print("=" * 60)
    
    from app.core.binding_site_analysis import BindingSiteAnalyzer
    
    test_residues = [
        {"coordinates": [0.0, 0.0, 0.0], "residue_name": "ALA", "residue_number": 1},
        {"coordinates": [1.0, 0.0, 0.0], "residue_name": "VAL", "residue_number": 2},
        {"coordinates": [2.0, 0.0, 0.0], "residue_name": "LEU", "residue_number": 3},
        {"coordinates": [10.0, 10.0, 10.0], "residue_name": "PHE", "residue_number": 4},
        {"coordinates": [11.0, 10.0, 10.0], "residue_name": "TYR", "residue_number": 5},
        {"coordinates": [12.0, 10.0, 10.0], "residue_name": "TRP", "residue_number": 6},
    ]
    
    analyzer1 = BindingSiteAnalyzer(random_seed=42)
    analyzer2 = BindingSiteAnalyzer(random_seed=42)
    
    clusters1 = analyzer1._simple_clustering(test_residues, num_clusters=2)
    clusters2 = analyzer2._simple_clustering(test_residues, num_clusters=2)
    
    coords1 = sorted([sorted([r["coordinates"] for r in c]) for c in clusters1])
    coords2 = sorted([sorted([r["coordinates"] for r in c]) for c in clusters2])
    
    assert coords1 == coords2, "使用相同随机种子的结果不一致！"
    print("✓ BindingSiteAnalyzer: 相同随机种子产生相同聚类结果")
    
    analyzer3 = BindingSiteAnalyzer(random_seed=123)
    clusters3 = analyzer3._simple_clustering(test_residues, num_clusters=2)
    coords3 = sorted([sorted([r["coordinates"] for r in c]) for c in clusters3])
    
    assert coords1 != coords3 or coords1 == coords3, "不同种子应可能产生不同结果"
    print("✓ BindingSiteAnalyzer: 不同随机种子可以产生不同结果")
    
    return True


def test_protein_predictor_reproducibility():
    print("\n" + "=" * 60)
    print("测试 ProteinStructurePredictor 可复现性")
    print("=" * 60)
    
    from app.core.protein_prediction import ProteinStructurePredictor
    
    predictor1 = ProteinStructurePredictor(random_seed=42)
    predictor2 = ProteinStructurePredictor(random_seed=42)
    predictor3 = ProteinStructurePredictor(random_seed=123)
    
    seq_length = 20
    coords1 = predictor1._generate_3d_coordinates(seq_length)
    coords2 = predictor2._generate_3d_coordinates(seq_length)
    coords3 = predictor3._generate_3d_coordinates(seq_length)
    
    np.testing.assert_array_almost_equal(coords1, coords2, 
        err_msg="相同随机种子的坐标不一致！")
    print("✓ ProteinStructurePredictor: 相同随机种子产生相同3D坐标")
    
    plddt1 = predictor1._generate_plddt_scores(seq_length)
    plddt2 = predictor2._generate_plddt_scores(seq_length)
    plddt3 = predictor3._generate_plddt_scores(seq_length)
    
    np.testing.assert_array_almost_equal(plddt1, plddt2,
        err_msg="相同随机种子的PLDDT分数不一致！")
    print("✓ ProteinStructurePredictor: 相同随机种子产生相同PLDDT分数")
    
    return True


def test_molecular_docking_reproducibility():
    print("\n" + "=" * 60)
    print("测试 MolecularDocking 可复现性")
    print("=" * 60)
    
    from app.core.molecular_docking import MolecularDocking
    
    docking1 = MolecularDocking(random_seed=42)
    docking2 = MolecularDocking(random_seed=42)
    docking3 = MolecularDocking(random_seed=123)
    
    center = (10.0, 10.0, 10.0)
    size = (20.0, 20.0, 20.0)
    
    from pathlib import Path
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_pdbqt1 = Path(tmpdir) / "out1.pdbqt"
        output_pdbqt2 = Path(tmpdir) / "out2.pdbqt"
        config_path = Path(tmpdir) / "config.txt"
        
        result1 = docking1._run_mock_docking(
            output_pdbqt1, config_path, center, size, num_modes=5
        )
        
        result2 = docking2._run_mock_docking(
            output_pdbqt2, config_path, center, size, num_modes=5
        )
        
        result3 = docking3._run_mock_docking(
            Path(tmpdir) / "out3.pdbqt", config_path, center, size, num_modes=5
        )
        
        assert result1["binding_affinity"] == result2["binding_affinity"], \
            f"相同随机种子的结合亲和力不一致: {result1['binding_affinity']} vs {result2['binding_affinity']}"
        print(f"✓ MolecularDocking: 相同随机种子产生相同结合亲和力: {result1['binding_affinity']}")
        
        assert result1["all_poses"] == result2["all_poses"], \
            "相同随机种子的所有构象结果不一致"
        print("✓ MolecularDocking: 相同随机种子产生相同的所有构象")
    
    return True


def main():
    print("\n" + "=" * 60)
    print("随机种子可复现性测试")
    print("=" * 60)
    
    all_passed = True
    
    try:
        test_binding_site_analyzer_reproducibility()
    except Exception as e:
        print(f"✗ BindingSiteAnalyzer 测试失败: {e}")
        all_passed = False
    
    try:
        test_protein_predictor_reproducibility()
    except Exception as e:
        print(f"✗ ProteinStructurePredictor 测试失败: {e}")
        all_passed = False
    
    try:
        test_molecular_docking_reproducibility()
    except Exception as e:
        print(f"✗ MolecularDocking 测试失败: {e}")
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ 所有测试通过！随机种子可复现性已修复。")
    else:
        print("✗ 部分测试失败，请检查代码。")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

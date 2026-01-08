import pytest
import numpy as np
from PepperoniPizzaEnv import PepperoniPizzaEnvYOLO
import tempfile
import os


# Flag to control whether test outputs are saved for inspection
SAVE_TEST_OUTPUTS = True
TEST_OUTPUT_DIR = "/workspaces/FPGA2026/test_outputs"


@pytest.fixture
def env():
    """Fixture to create a fresh environment for each test"""
    return PepperoniPizzaEnvYOLO()


@pytest.fixture(autouse=True)
def ensure_output_dir():
    """Ensure output directory exists if SAVE_TEST_OUTPUTS is True"""
    if SAVE_TEST_OUTPUTS:
        os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    yield


def test_different_seeds_produce_different_states(env: PepperoniPizzaEnvYOLO):
    """Test that different seeds produce different initial observations and environment states"""
    obs1, info1 = env.reset(seed=42)
    obs2, info2 = env.reset()
    obs3, info3 = env.reset(seed=42)  # Same seed as obs1
    
    # Different seeds should produce different observations
    assert not np.allclose(obs1, obs2), "Different seeds should produce different observations"
    
    # Different seeds should produce different number of pepperonis
    assert info1['num_pepperonis'] != info2['num_pepperonis'] or \
           info1['num_people'] != info2['num_people'], \
           "Different seeds should produce different environment configurations"
    
    # Same seed should produce identical observations (deterministic)
    assert np.allclose(obs1, obs3), "Same seed should produce identical observations"
    assert info1['num_pepperonis'] == info3['num_pepperonis'], \
           "Same seed should produce identical pepperoni count"
    assert info1['num_people'] == info3['num_people'], \
           "Same seed should produce identical people count"


def test_render_pizza_with_action(env: PepperoniPizzaEnvYOLO):
    """Test render_pizza_with_action with real action data"""
    # Reset environment with fixed seed for reproducibility
    obs, info = env.reset(seed=123)
    
    num_people = info['num_people']
    
    # Create realistic action data
    # Action format: [cut_angle, 16 slice_scores]
    # Simulate cuts at equal angles
    num_cuts = num_people
    cut_angles = np.linspace(0, 360 - 360/num_cuts, num_cuts)
    
    # Create slice scores (represents slice quality/preference)
    num_slices = num_cuts * 2  # Each cut produces 2 rays
    slice_scores = np.random.uniform(0, 180, size=16)  # 16 possible slices
    
    # Create assignment (map each slice to a person)
    assignment = np.arange(num_slices) % num_people
    
    # Use temporary directory or persistent output directory
    if SAVE_TEST_OUTPUTS:
        output_dir = TEST_OUTPUT_DIR
        save_path = os.path.join(output_dir, "test_render_basic.png")
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_render.png")
    
    # Should not raise any exceptions
    env.render_pizza_with_action(
        cut_angles_deg=cut_angles,
        assignment=assignment,
        save_path=save_path
    )
    
    # Verify the file was created
    assert os.path.exists(save_path), "Rendered image file should exist"
    assert os.path.getsize(save_path) > 0, "Rendered image file should not be empty"
    
    if SAVE_TEST_OUTPUTS:
        print(f"\n✓ Test output saved: {save_path}")


def test_render_pizza_different_configurations(env: PepperoniPizzaEnvYOLO):
    """Test render_pizza_with_action with different pizza and assignment configurations"""
    # Test multiple random seeds to ensure rendering works across different pizzas
    for seed in [42, 99, 256]:
        obs, info = env.reset(seed=seed)
        num_people = info['num_people']
        num_cuts = num_people
        
        cut_angles = np.linspace(0, 360 - 360/num_cuts, num_cuts)
        slice_scores = np.random.uniform(0, 180, size=16)
        num_slices = num_cuts * 2
        assignment = np.arange(num_slices) % num_people
        
        if SAVE_TEST_OUTPUTS:
            output_dir = TEST_OUTPUT_DIR
            save_path = os.path.join(output_dir, f"test_render_seed_{seed}.png")
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                save_path = os.path.join(tmpdir, f"test_render_seed_{seed}.png")
        
        # Should complete without errors
        env.render_pizza_with_action(
            cut_angles_deg=cut_angles,
            assignment=assignment,
            save_path=save_path,
            alpha_slice=0.15
        )
        
        assert os.path.exists(save_path), f"Render should succeed for seed {seed}"
        
        if SAVE_TEST_OUTPUTS:
            print(f"\n✓ Test output saved: {save_path}")
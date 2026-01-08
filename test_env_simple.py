import pytest
import numpy as np
from PepperoniPizzaEnv import PepperoniPizzaEnvYOLO
import gymnasium as gym


@pytest.fixture
def env():
    """Fixture to create a fresh environment for each test"""
    return PepperoniPizzaEnvYOLO()

def test_basic_initialization(env: PepperoniPizzaEnvYOLO):
    """Test basic environment initialization"""
    obs, info = env.reset(seed=42)
    
    assert obs is not None, "Observation should not be None"
    assert info is not None, "Info should not be None"
    assert obs.shape[0] == 1 + env.max_pepperonis, "Observation shape mismatch"
    assert obs.shape[1] == 5, "Observation should have 5 features"
    assert 'num_people' in info
    assert 'num_pepperonis' in info
    assert info['num_people'] >= 2 and info['num_people'] <= 8

def test_step_action(env: PepperoniPizzaEnvYOLO):
    """Test step with random action"""
    env.reset(seed=42)
    action = env.action_space = gym.spaces.Box(low=-1, high=1, shape=(18,)).sample()
    
    result = env.step(action)
    assert len(result) == 5, "Step should return (obs, reward, terminated, truncated, info)"
    
    obs, reward, terminated, truncated, info = result
    assert isinstance(reward, (int, float)), "Reward should be numeric"
    assert isinstance(terminated, bool), "Terminated should be boolean"
    assert isinstance(truncated, bool), "Truncated should be boolean"
    assert 'phase' in info

def test_multiple_steps(env: PepperoniPizzaEnvYOLO):
    """Test multiple steps in sequence"""
    obs, _ = env.reset(seed=123)
    total_reward = 0
    
    for i in range(4):
        action = env.action_space = gym.spaces.Box(low=-1, high=1, shape=(18,)).sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated:
            break
    
    assert total_reward >= 0, "Total reward should be non-negative"

def test_invalid_phase_transition(env: PepperoniPizzaEnvYOLO):
    """Test termination when same phase is chosen twice in a row"""
    obs, info = env.reset(seed=42)
    assert info['phase'] == "", "Initial phase should be empty"
    
    # First action: valid cut phase
    action1 = np.zeros(18)
    action1[0] = 45.0
    action1[1:17] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]  # dummy people assignments
    action1[17] = -0.5  # cut phase
    obs, reward, terminated, truncated, info = env.step(action1)
    
    assert not terminated, "First valid action should not terminate"
    assert info['phase'] == "cut", "Should transition to assign phase"
    
    # Second action: try to cut again (same phase twice)
    action2 = np.zeros(18)
    action2[0] = 90.0
    action2[1:17] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]  # dummy people assignments
    action2[17] = -0.5  # force cut phase again
    obs, reward, terminated, truncated, info = env.step(action2)
    
    assert terminated, "Should terminate when trying to cut twice in a row"

def test_max_steps_exceeded(env: PepperoniPizzaEnvYOLO):
    """Test termination when max steps (num_people * 2) is exceeded"""
    obs, info = env.reset(seed=99)
    num_people = info['num_people']
    max_steps = num_people * 2
    
    # Alternate between cut and assign phases correctly
    for step_idx in range(max_steps + 2):
        action = np.zeros(18)
        action[0] = 45.0 + step_idx * 10
        action[1:17] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8]  # dummy people assignments 

        if step_idx % 2 == 0:
            action[17] = -0.5  # cut phase
        else:
            action[17] = 0.5   # assign phase
        
        obs, reward, terminated, truncated, info = env.step(action)
        print(info)
        if step_idx < (max_steps - 1):
            assert not terminated, f"Should not terminate before step {max_steps}"
        
        if terminated:
            assert info['current_step'] == max_steps, \
                f"Should terminate at max_steps={max_steps}, but terminated at {info['current_step']}"
            break
    else:
        pytest.fail("Episode did not terminate after max steps")

def test_observation_shape_consistency(env: PepperoniPizzaEnvYOLO):
    """Test that observation shape remains consistent across steps"""
    obs1, _ = env.reset(seed=42)
    initial_shape = obs1.shape
    
    for _ in range(3):
        action = env.action_space = gym.spaces.Box(low=-1, high=1, shape=(18,)).sample()
        obs, _, _, _, _ = env.step(action)
        assert obs.shape == initial_shape, "Observation shape should remain consistent"

def test_action_space(env: PepperoniPizzaEnvYOLO):
    """Test action space properties"""
    env.reset(seed=42)
    action = env.action_space = gym.spaces.Box(low=-1, high=1, shape=(18,)).sample()
    
    assert action.shape == (18,), "Action should have 18 dimensions"
    assert np.all(action >= -1) and np.all(action <= 1), "Action should be in [-1, 1]"
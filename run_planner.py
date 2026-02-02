import argparse
from multi_drone import MultiDroneUnc

# Replace this with your own online planner
#from dummy_planner import DummyPlanner
from my_mcts_planner import MyMCTSPlanner

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, required=True, help="Path to the yaml configuration file")

parser.add_argument('--budget', type=float, default=1.0,
                    help="Planning time per step in seconds (e.g., 0.25 / 0.5 / 1.0 / 2.0)")
parser.add_argument('--k', type=int, default=3,
                    help="Per-drone shortlist size K (default 3)")
parser.add_argument('--uct', type=float, default=1.0,
                    help="UCT exploration constant c")
parser.add_argument('--pw_c', type=float, default=1.0,
                    help="Progressive widening coefficient C_pw")
parser.add_argument('--pw_alpha', type=float, default=0.5,
                    help="Progressive widening exponent alpha")
parser.add_argument('--hmax', type=int, default=50,
                    help="Rollout max depth")
parser.add_argument('--eps', type=float, default=0.1,
                    help="Rollout epsilon for epsilon-greedy")

args = parser.parse_args()

def run(env, planner, planning_time_per_step=1.0):
    # Set the simulator to the initial state
    current_state = env.reset()
    num_steps = 0
    total_discounted_reward = 0.0
    history = []

    while True:
        # Use MCTS to plan an action from the current state
        action = planner.plan(current_state, planning_time_per_step)

        # Apply the action to the environment
        next_state, reward, done, info = env.step(action)        

        # Accumulate discounted reward
        total_discounted_reward += (env.get_config().discount_factor ** num_steps) * reward

        # Log trajectory
        history.append((current_state, action, reward, next_state, done, info))

        # Move forward
        current_state = next_state
        num_steps += 1

        if done or num_steps >= env.get_config().max_num_steps:
            break

    return total_discounted_reward, history

# Instantiate the environment with the given config
env = MultiDroneUnc(args.config)

# Instantiate the planner
# planner = DummyPlanner(env, a_param=1.0, b_param=2)

planner = MyMCTSPlanner(
    env,
    K_per_drone=args.k,
    c_uct=args.uct,
    C_pw=args.pw_c,
    alpha_pw=args.pw_alpha,
    rollout_eps=args.eps,
    rollout_hmax=args.hmax
)

# Run the planning loop
total_discounted_reward, history = run(env, planner, planning_time_per_step=args.budget)
print(f"success: {history[-1][5]['success']}, Total discounted reward: {total_discounted_reward}")
env.show()
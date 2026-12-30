import gymnasium as gym
import numpy as np
import pickle as pkl

# Create Environment
cliffEnv = gym.make("CliffWalking-v1", render_mode="ansi")

# Initialize Q-table
q_table = np.zeros(shape=(48,4))

# Parameters
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 0.9
NUM_EPISODE = 500

# Epsilon-greedy policy
def policy(state,explore=0.0):
    action = int(np.argmax(q_table[state]))
    if np.random.random() <= explore:
        action = int(np.random.randint(0,4))
    return action

#Training
for episode in range(NUM_EPISODE):
    done = False
    total_reward = 0
    episode_length = 0
    state,info = cliffEnv.reset()
    # action = policy(state,EPSILON)
    while not done:
        # Select Action
        action = policy(state,EPSILON)
        # Take Action
        next_state, reward, terminated, truncated, info = cliffEnv.step(action)
        # Check Termination
        done = terminated or truncated
        # select next action only if episode continues
        if not done:
            # Q-Learning UPDATE
            q_table[state][action] += ALPHA * (reward + GAMMA*np.max(q_table[next_state]) - q_table[state][action])
        else:
            # Terminal state update
            q_table[state][action] += ALPHA * (reward - q_table[state][action])

        # Update state
        state = next_state

        total_reward += reward
        episode_length += 1
    print("Episode: ",episode,"Episode Length: ",episode_length,"Total Reward:", total_reward)

# Close Environment
cliffEnv.close()

# Save Q-table
pkl.dump(q_table,open("q_learning_q_table.pkl","wb"))
print("Training Complete. Q Table Saved")
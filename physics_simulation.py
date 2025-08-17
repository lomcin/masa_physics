import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from typing import Tuple
from physics_model import *

def calculate_position_numpy(initial_position: float, initial_velocity: float, 
                           acceleration: float, time: np.ndarray) -> np.ndarray:
    """
    Calculate position using numpy arrays with the equation:
    position = initial_position + initial_velocity * time + 0.5 * acceleration * time^2
    """
    return initial_position + initial_velocity * time + 0.5 * acceleration * time**2

def calculate_position_torch(initial_position: float, initial_velocity: float, 
                           acceleration: float, time: torch.Tensor) -> torch.Tensor:
    """
    Calculate position using PyTorch tensors with the same physics equation
    """
    return initial_position + initial_velocity * time + 0.5 * acceleration * time**2

def calculate_velocity(initial_velocity: float, acceleration: float, time: np.ndarray) -> np.ndarray:
    """
    Calculate velocity using the equation: velocity = initial_velocity + acceleration * time
    """
    return initial_velocity + acceleration * time

def calculate_speed(velocity: np.ndarray) -> np.ndarray:
    """
    Calculate speed (magnitude of velocity) - for 1D motion, this is just the absolute value
    """
    return np.abs(velocity)

def main():
    # Set device for PyTorch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Physics parameters
    initial_position = 0.0  # meters
    initial_velocity = 5.0  # m/s
    acceleration = -2.0     # m/s² (negative for deceleration)
    
    # Time array
    time_max = 5.0  # seconds
    dt = 0.01       # time step
    time = np.arange(0, time_max + dt, dt)
    
    print(f"Physics Simulation Parameters:")
    print(f"Initial Position: {initial_position} m")
    print(f"Initial Velocity: {initial_velocity} m/s")
    print(f"Acceleration: {acceleration} m/s²")
    print(f"Time Range: 0 to {time_max} seconds")
    print(f"Time Step: {dt} seconds")
    print()
    
    # Calculate using numpy
    print("Calculating with NumPy...")
    position_numpy = calculate_position_numpy(initial_position, initial_velocity, acceleration, time)
    velocity_numpy = calculate_velocity(initial_velocity, acceleration, time)
    acceleration_numpy = np.full_like(time, acceleration)
    speed_numpy = calculate_speed(velocity_numpy)
    
    # Calculate using PyTorch
    print("Calculating with PyTorch...")
    time_torch = torch.tensor(time, dtype=torch.float32)
    position_torch = calculate_position_torch(initial_position, initial_velocity, acceleration, time_torch)
    velocity_torch = calculate_velocity(initial_velocity, acceleration, time_torch)
    acceleration_torch = torch.full_like(time_torch, acceleration)
    position_torch_np = position_torch.numpy()  # Convert back to numpy for plotting
    
    # Verify results are the same
    position_diff = np.max(np.abs(position_numpy - position_torch_np))
    print(f"Maximum difference between NumPy and PyTorch results: {position_diff:.2e}")
    print()
    
    # Find interesting points
    max_position_idx = np.argmax(position_numpy)
    max_position_time = time[max_position_idx]
    max_position = position_numpy[max_position_idx]
    
    zero_velocity_idx = np.argmin(np.abs(velocity_numpy))
    zero_velocity_time = time[zero_velocity_idx]
    
    print(f"Maximum position: {max_position:.2f} m at time {max_position_time:.2f} s")
    print(f"Velocity closest to zero: {velocity_numpy[zero_velocity_idx]:.2f} m/s at time {zero_velocity_time:.2f} s")
    print()
    
    # Create plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Physics Simulation: Position, Velocity, and Speed vs Time', fontsize=16)
    
    # Position plot
    ax1.plot(time, position_numpy, 'b-', linewidth=2, label='Position')
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.axvline(x=max_position_time, color='r', linestyle='--', alpha=0.7, 
                label=f'Max at {max_position_time:.2f}s')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Position (m)')
    ax1.set_title('Position vs Time')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Velocity plot
    ax2.plot(time, velocity_numpy, 'g-', linewidth=2, label='Velocity')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax2.axvline(x=zero_velocity_time, color='r', linestyle='--', alpha=0.7,
                label=f'Zero at {zero_velocity_time:.2f}s')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.set_title('Velocity vs Time')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Speed plot
    ax3.plot(time, speed_numpy, 'm-', linewidth=2, label='Speed')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Speed (m/s)')
    ax3.set_title('Speed vs Time')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Phase space plot (Position vs Velocity)
    ax4.plot(position_numpy, velocity_numpy, 'c-', linewidth=2, label='Trajectory')
    ax4.scatter(position_numpy[0], velocity_numpy[0], color='g', s=100, 
               label='Start', zorder=5)
    ax4.scatter(position_numpy[-1], velocity_numpy[-1], color='r', s=100, 
               label='End', zorder=5)
    ax4.set_xlabel('Position (m)')
    ax4.set_ylabel('Velocity (m/s)')
    ax4.set_title('Phase Space: Position vs Velocity')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    # plt.show()
    
    # Print final values
    print("Final Results:")
    print(f"Final Position: {position_numpy[-1]:.2f} m")
    print(f"Final Velocity: {velocity_numpy[-1]:.2f} m/s")
    print(f"Final Speed: {speed_numpy[-1]:.2f} m/s")
    
    # Demonstrate PyTorch gradient calculation
    print("\nPyTorch Gradient Demonstration:")
    time_tensor = torch.tensor([2.0], requires_grad=True, dtype=torch.float32)
    position_tensor = calculate_position_torch(initial_position, initial_velocity, acceleration, time_tensor)
    
    # Calculate gradient (derivative of position with respect to time = velocity)
    position_tensor.backward()
    calculated_velocity = time_tensor.grad.item()
    expected_velocity = initial_velocity + acceleration * 2.0
    
    print(f"Position at t=2.0s: {position_tensor.item():.2f} m")
    print(f"Calculated velocity (gradient): {calculated_velocity:.2f} m/s")
    print(f"Expected velocity: {expected_velocity:.2f} m/s")
    print(f"Gradient calculation correct: {abs(calculated_velocity - expected_velocity) < 1e-6}")


    model = PhysicsNet()
    # v stacked values of position, velocity, and acceleration
    dataset_inputs = torch.stack((position_torch, velocity_torch, acceleration_torch), dim=0)
    dataset_targets = torch.stack((position_torch, velocity_torch), dim=0)
    print(dataset_inputs.shape)
    print(dataset_targets.shape)

    # reshape the inputs to (batch_size, features, time_steps)
    dataset_inputs = dataset_inputs.unsqueeze(0)
    dataset_targets = dataset_targets.unsqueeze(0)
    print(dataset_inputs.shape)
    print(dataset_targets.shape)

    # create a custom dataset using inputs and targets
    dataset = torch.utils.data.TensorDataset(dataset_inputs, dataset_targets)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    train(model=model,dataloader=dataloader,epochs=15000,lr=1e-3)

    # test the model
    test_inputs = torch.stack((position_torch, velocity_torch, acceleration_torch), dim=0)
    test_targets = torch.stack((position_torch, velocity_torch), dim=0)
    # reshape the inputs to (batch_size, features, time_steps)
    test_inputs = test_inputs.unsqueeze(0)
    test_targets = test_targets.unsqueeze(0)
    print(test_inputs.shape)
    print(test_targets.shape)
    test_dataset = torch.utils.data.TensorDataset(test_inputs, test_targets)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=True)


    position_output = []
    velocity_output = []

    for inputs, targets in test_dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        # save the outputs and targets for plotting
        outputs = outputs.detach().cpu().numpy()
        print(f"outputs: {outputs}")
        print(f"outputs shape: {outputs.shape}")
        position_output = outputs[0,0,:]
        velocity_output = outputs[0,1,:]
        # print(targets)
        # break

    # plot the model's output
    position_output = np.array(position_output)
    plt.figure(figsize=(10, 6))
    plt.plot(time, position_numpy, 'b-', linewidth=2, label='Position')
    plt.plot(time, position_output.flatten(), 'r-', linewidth=2, label='Model Output')
    plt.xlabel('Time (s)')
    plt.ylabel('Position (m)')
    plt.title('Model Output vs Actual Position')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # plot the model's output for velocity
    plt.figure(figsize=(10, 6))
    plt.plot(time, velocity_numpy, 'b-', linewidth=2, label='Velocity')
    plt.plot(time, velocity_output.flatten(), 'r-', linewidth=2, label='Model Output')
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Model Output vs Actual Velocity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    

    # combine the position and velocity output into a single plot
    # plt.figure(figsize=(10, 6))
    # plt.plot(time, position_numpy, 'b-', linewidth=2, label='Position')
    # plt.plot(time, position_output.flatten(), 'r-', linewidth=2, label='Model Output')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Position (m)')
    # plt.title('Model Output vs Actual Position')
    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.show()

    # print the model weights
    print(model.conv.weight)
    print(model.conv.bias)

if __name__ == "__main__":
    main()

# Masa Physics Simulation

A Python-based physics simulation project that demonstrates classical mechanics calculations using both NumPy and PyTorch, with an integrated neural network model for physics prediction.

## 🚀 Features

- **Classical Mechanics Calculations**: Implements 1D motion equations for position, velocity, and acceleration
- **Dual Implementation**: Calculations performed using both NumPy and PyTorch for comparison
- **Neural Network Integration**: PhysicsNet model that learns to predict position and velocity from input parameters
- **Comprehensive Visualization**: Multiple plots including position vs time, velocity vs time, speed vs time, and phase space
- **Gradient Calculation**: Demonstrates automatic differentiation using PyTorch for physics applications
- **GPU Support**: Automatic CUDA detection and utilization when available

## 📋 Requirements

- Python 3.7+
- NumPy >= 1.21.0
- PyTorch >= 1.9.0
- Matplotlib >= 3.5.0

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd masa_physics
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🏗️ Project Structure

```
masa_physics/
├── physics_simulation.py    # Main simulation script
├── physics_model.py         # Neural network model definition
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🔬 Physics Equations

The simulation implements the following classical mechanics equations:

- **Position**: `s(t) = s₀ + v₀t + ½at²`
- **Velocity**: `v(t) = v₀ + at`
- **Speed**: `|v(t)|` (magnitude of velocity)

Where:
- `s₀` = initial position
- `v₀` = initial velocity  
- `a` = acceleration
- `t` = time

## 🧠 Neural Network Model

The `PhysicsNet` class implements a 1D convolutional neural network that:
- Takes 3 input features (position, velocity, acceleration)
- Outputs 2 features (predicted position, predicted velocity)
- Uses a kernel size of 1 for point-wise operations
- Trains using MSE loss and Adam optimizer

## 🚀 Usage

### Basic Simulation

Run the main simulation script:
```bash
python physics_simulation.py
```

This will:
1. Calculate physics quantities using both NumPy and PyTorch
2. Train the neural network model
3. Generate comparison plots
4. Display final results and model performance

### Model Training

The neural network is automatically trained on the generated physics data:
- **Epochs**: 15,000 (configurable)
- **Learning Rate**: 1e-3 (configurable)
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam

### Visualization

The simulation generates several plots:
- **Position vs Time**: Shows the object's position over time with maximum point marked
- **Velocity vs Time**: Displays velocity changes with zero-velocity point marked
- **Speed vs Time**: Shows the magnitude of velocity over time
- **Phase Space**: Position vs Velocity trajectory plot
- **Model Comparison**: Neural network predictions vs actual physics calculations

## 📊 Example Output

The simulation demonstrates:
- Initial position: 0.0 m
- Initial velocity: 5.0 m/s  
- Acceleration: -2.0 m/s² (deceleration)
- Time range: 0 to 5 seconds
- Time step: 0.01 seconds

Key results include:
- Maximum position and corresponding time
- Time when velocity approaches zero
- Final position, velocity, and speed values
- Gradient calculation verification using PyTorch

## 🔧 Customization

### Physics Parameters
Modify the physics constants in `main()`:
```python
initial_position = 0.0  # meters
initial_velocity = 5.0  # m/s
acceleration = -2.0     # m/s²
time_max = 5.0         # seconds
dt = 0.01              # time step
```

### Training Parameters
Adjust the training configuration:
```python
train(model=model, dataloader=dataloader, epochs=15000, lr=1e-3)
```

### Model Architecture
Modify the neural network in `physics_model.py`:
```python
class PhysicsNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Customize network architecture here
        self.conv = nn.Conv1d(in_channels=3, out_channels=2, kernel_size=1)
```

## 🧪 Technical Details

### Data Format
- **Inputs**: (batch_size, features, time_steps) = (1, 3, 501)
- **Targets**: (batch_size, features, time_steps) = (1, 2, 501)
- **Features**: [position, velocity, acceleration] → [predicted_position, predicted_velocity]

### Device Handling
- Automatic CUDA detection and utilization
- Falls back to CPU if GPU unavailable
- All tensors moved to appropriate device during training

### Gradient Verification
The simulation includes a demonstration of PyTorch's automatic differentiation:
- Calculates ∂s/∂t (velocity) at t=2.0s
- Compares with analytical solution
- Verifies gradient calculation accuracy

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🎯 Future Enhancements

- [ ] Support for 2D/3D motion
- [ ] More complex physics scenarios (pendulum, spring-mass systems)
- [ ] Advanced neural network architectures
- [ ] Real-time simulation capabilities
- [ ] Export functionality for external analysis tools

## 📚 References

- Classical Mechanics fundamentals
- PyTorch documentation and tutorials
- NumPy scientific computing
- Matplotlib visualization library

---

**Note**: This project is designed for educational and research purposes in physics simulation and machine learning applications.

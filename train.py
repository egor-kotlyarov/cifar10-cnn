from network import train

train(
    epochs=50,
    eta=1e-3,
    batch_size=64,
    path="model.pth"
)
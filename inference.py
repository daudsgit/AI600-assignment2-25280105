import torch
from model import ChampionMLP

def load_model(path="champion_model.pth"):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = ChampionMLP()
    model.load_state_dict(torch.load(path, map_location=device))
    
    model.to(device)
    model.eval()
    return model

def predict(model, input_tensor):
    
    device = next(model.parameters()).device
    
    if len(input_tensor.shape) == 2: # if (784,)
        input_tensor = input_tensor.unsqueeze(0)
        
    input_tensor = input_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        prediction = torch.argmax(outputs, dim=1)
        
    return prediction.item()

if __name__ == "__main__":
    try:
        m = load_model()
        print("Success: Model and weights loaded correctly!")
    except Exception as e:
        print(f"Error loading model: {e}")
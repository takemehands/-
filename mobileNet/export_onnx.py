import torch
from torchvision.models.segmentation import lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights

def get_model(num_classes):
    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT 
    model = lraspp_mobilenet_v3_large(weights=weights)
    model.classifier.low_classifier = torch.nn.Conv2d(40, num_classes, 1)
    model.classifier.high_classifier = torch.nn.Conv2d(128, num_classes, 1)
    return model

class ONNXExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model(x)['out']

def export_to_onnx():
    # 类别与训练一致
    num_classes = 35 
    base_model = get_model(num_classes)
    # 加载最佳权重
    weights_path = "mobilenet_v3_cityscapes_best.pth"
    base_model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    model = ONNXExportWrapper(base_model)
    model.eval()
    dummy_input = torch.randn(1, 3, 512, 1024, dtype=torch.float32)
    onnx_file_name = "mobilenet_v3_cityscapes.onnx"  
    # 执行导出
    torch.onnx.export(
        model,                      
        dummy_input,               
        onnx_file_name,            
        export_params=True,         
        opset_version=18,          
        do_constant_folding=True,   
        input_names=['input_image'],
        output_names=['prediction'] 
    )
    
    print(f"\n 模型导出为: {onnx_file_name}")

if __name__ == "__main__":
    export_to_onnx()
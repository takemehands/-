from rknn.api import RKNN
import os

def export_rknn_model():
    onnx_model = 'mobilenet_v3_cityscapes.onnx'
    rknn_model = 'mobilenet_v3_cityscapes.rknn'
    dataset_txt = 'dataset.txt'
    rknn = RKNN(verbose=True)
    rknn.config(
        mean_values=[[0, 0, 0]], 
        std_values=[[255, 255, 255]], 
        target_platform='rk3588' 
    )
    ret = rknn.load_onnx(model=onnx_model)
    if ret != 0:
        print(" 加载 ONNX 失败 ")
        return
    ret = rknn.build(
        do_quantization=True,     
        dataset=dataset_txt,      
        rknn_batch_size=1      
    )
    if ret != 0:
        print("构建 RKNN 失败！")
        return
    print(f" 导出 RKNN 模型至: {rknn_model}")
    ret = rknn.export_rknn(rknn_model)
    if ret != 0:
        print(" 导出 RKNN 失败 ")
        return
    print(" RKNN 模型转换成功 ")
    rknn.release()
if __name__ == '__main__':
    if not os.path.exists('mobilenet_v3_cityscapes.onnx'):
        print(" 找不到 ONNX 文件 ")
    elif not os.path.exists('dataset.txt'):
        print(" 找不到 dataset.txt ")
    else:
        export_rknn_model()
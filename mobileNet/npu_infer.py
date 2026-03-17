import cv2
import numpy as np
from rknnlite.api import RKNNLite 

CITYSCAPES_COLOR_MAP = np.array([
    [128, 64, 128],  # 0: 道路 (紫)
    [244, 35, 232],  # 1: 人行道 (粉)
    [70, 70, 70],    # 2: 建筑 (灰)
    [102, 102, 156], # 3: 墙壁
    [190, 153, 153], # 4: 栅栏
    [153, 153, 153], # 5: 柱子
    [250, 170, 30],  # 6: 交通灯 (黄)
    [220, 220, 0],   # 7: 交通标志
    [107, 142, 35],  # 8: 植被 (绿)
    [152, 251, 152], # 9: 地形
    [70, 130, 180],  # 10: 天空 (蓝)
    [220, 20, 60],   # 11: 人 (红)
    [255, 0, 0],     # 12: 骑手
    [0, 0, 142],     # 13: 汽车 (深蓝)
    [0, 0, 70],      # 14: 卡车
    [0, 60, 100],    # 15: 公交车
    [0, 80, 100],    # 16: 火车
    [0, 0, 230],     # 17: 摩托车
    [119, 11, 32],   # 18: 自行车
    # ... 其他类别默认涂黑
] + [[0, 0, 0]] * 16, dtype=np.uint8) 

def main():
    model_path = 'mobilenet_v3_cityscapes.rknn'
    img_path = 'test.png' 
    rknn = RKNNLite()
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print("加载 RKNN 模型失败")
        return
    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
    if ret != 0:
        print("初始化 NPU 运行时失败")
        return
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (1024, 512))
    img = np.expand_dims(img, axis=0)
    outputs = rknn.inference(inputs=[img])
    pred_tensor = outputs[0][0] 
    pred_mask = np.argmax(pred_tensor, axis=0)
    color_mask = CITYSCAPES_COLOR_MAP[pred_mask]
    color_mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
    cv2.imwrite('result_mask.png', color_mask_bgr)
    print("彩色分割结果已保存为 result_mask.png")
    rknn.release()

if __name__ == '__main__':
    main()  

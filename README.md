![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ba0c8bfe56554891a89fdf050253da4b.png)
城市步行道路便捷性检测数据集，4912张，全部为原始图像无增强处理，提供yolo和voc两种标注方式
5类，标注数量：
necesita rampa: 1745 - 需要坡道：1745
dificulta el paso: 6533 - 阻碍通行：6533
rampa inaccesible: 800 - 坡道无法通行：800
suelo inestable: 2435 - 地面不稳定：2435
inaccesible por obras: 1185 - 由于施工无法通行：1185
image num: 4912![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fe7605c93549465c971b459785b30892.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3df734b831624d0dba72cd3b1c00300d.png)
好的，让我们继续细化如何使用YOLOv5进行城市步行道路便捷性检测，并处理两种标注方式（YOLO和VOC）。以下是详细的步骤和代码示例。

### 1. 数据集准备

#### 1.1. 数据集结构
确保你的数据集按照以下结构组织：

```
urban_pathway_detection/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
├── VOC/
│   ├── Annotations/
│   ├── JPEGImages/
│   ├── ImageSets/
│   │   └── Main/
│   └── SegmentationClass/
│
└── data.yaml
```

#### 1.2. 创建数据配置文件 (`data.yaml`)

```yaml
train: ./urban_pathway_detection/images/train
val: ./urban_pathway_detection/images/val
test: ./urban_pathway_detection/images/test

nc: 5  # 类别数量（5类）
names: ['necesita rampa', 'dificulta el paso', 'rampa inaccesible', 'suelo inestable', 'inaccesible por obras']  # 类别名称

# 下载数据集
download: ''
```

### 2. 数据转换

#### 2.1. VOC 标注转换为 YOLO 标注
YOLOv5 需要的标注格式与 VOC 格式不同。VOC 标注通常包含 XML 文件，而 YOLO 标注是文本文件，每行包含一个边界框的坐标和类别。

```python
import os
import xml.etree.ElementTree as ET

def convert_voc_to_yolo(voc_dir, yolo_dir):
    if not os.path.exists(yolo_dir):
        os.makedirs(yolo_dir)
    
    for xml_file in os.listdir(os.path.join(voc_dir, 'Annotations')):
        if xml_file.endswith('.xml'):
            xml_path = os.path.join(voc_dir, 'Annotations', xml_file)
            img_path = os.path.join(voc_dir, 'JPEGImages', xml_file[:-4] + '.jpg')
            img = cv2.imread(img_path)
            h, w, _ = img.shape
            
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            yolo_file = os.path.join(yolo_dir, xml_file[:-4] + '.txt')
            
            with open(yolo_file, 'w') as f:
                for obj in root.findall('object'):
                    name = obj.find('name').text
                    bbox = obj.find('bndbox')
                    xmin = int(bbox.find('xmin').text)
                    ymin = int(bbox.find('ymin').text)
                    xmax = int(bbox.find('xmax').text)
                    ymax = int(bbox.find('ymax').text)
                    
                    x_center = (xmin + xmax) / (2 * w)
                    y_center = (ymin + ymax) / (2 * h)
                    width = (xmax - xmin) / w
                    height = (ymax - ymin) / h
                    
                    class_id = ['necesita rampa', 'dificulta el paso', 'rampa inaccesible', 'suelo inestable', 'inaccesible por obras'].index(name)
                    
                    f.write(f'{class_id} {x_center} {y_center} {width} {height}\n')

# 示例用法
convert_voc_to_yolo('./urban_pathway_detection/VOC', './urban_pathway_detection/labels/train')
```

### 3. 安装YOLOv5
确保你已经安装了YOLOv5。

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

### 4. 训练模型

#### 4.1. 配置训练
使用YOLOv5进行城市步行道路便捷性检测。以下是一个示例命令：

```bash
python train.py --data ./urban_pathway_detection/data.yaml --img 640 --batch 16 --epochs 100 --name yolov5_custom_urban_pathway_detection --weights yolov5s.pt
```

### 5. 评估模型

#### 5.1. 运行评估
在验证集上评估训练好的模型：

```bash
python val.py --data ./urban_pathway_detection/data.yaml --weights runs/train/yolov5_custom_urban_pathway_detection/weights/best.pt
```

#### 5.2. 可视化结果
你可以使用`val`命令的`--save`标志来可视化结果：

```bash
python val.py --data ./urban_pathway_detection/data.yaml --weights runs/train/yolov5_custom_urban_pathway_detection/weights/best.pt --save
```

### 6. 示例代码

#### 6.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./urban_pathway_detection/images/train', './urban_pathway_detection/images/train_resized')
resize_images('./urban_pathway_detection/images/val', './urban_pathway_detection/images/val_resized')
resize_images('./urban_pathway_detection/images/test', './urban_pathway_detection/images/test_resized')
```

### 7. 运行和调试

确保你的环境配置正确，并且所有依赖项都已安装。运行模型训练和评估时，确保模型文件路径正确，并且数据集路径正确。


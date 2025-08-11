import json

class BehaviorClassifier:
    def __init__(self, json_path='labels.json'):
        self.labels_data = self._load_labels(json_path)
        self.all_descriptions = self._get_all_descriptions()
        self.lookup_map = self._create_lookup_map()

    def _load_labels(self, json_path):
        """加载JSON文件并返回数据"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"错误: 文件 '{json_path}' 未找到。")
            return []
        except json.JSONDecodeError:
            print(f"错误: 文件 '{json_path}' 不是有效的JSON格式。")
            return []

    def _get_all_descriptions(self):
        """
        从加载的数据中提取所有具体的行为描述，生成一个扁平化的列表。
        这个列表将用于你的 video-text 相似度计算。
        """
        descriptions_list = []
        for category in self.labels_data:
            for subcategory in category['subcategories']:
                descriptions_list.extend(subcategory['descriptions'])
        return descriptions_list

    def _create_lookup_map(self):
        """
        创建一个从'具体描述'到'其层级分类'的快速查找字典。
        这是实现“自动找到对应层级”的核心。
        """
        lookup = {}
        for category in self.labels_data:
            for subcategory in category['subcategories']:
                for description in subcategory['descriptions']:
                    lookup[description] = {
                        "category_name": category['category_name'],
                        "subcategory_name": subcategory['subcategory_name'],
                        "category_id": category['category_id'],
                        "description": description
                    }
        return lookup

    def get_hierarchy(self, description_text):
        """
        根据模型输出的具体行为描述，返回其层级分类信息。
        """
        return self.lookup_map.get(description_text, "未找到该描述的分类信息")

# # --- 使用示例 ---

# # 1. 初始化分类器，它会自动加载文件并构建所需的数据结构
# classifier = BehaviorClassifier('behavior_labels.json')

# # 2. 获取用于模型计算的扁平化标签列表 (the list)
# # 这就是你需要的 list，可以送入你的模型进行相似度计算
# all_labels_for_model = classifier.all_descriptions
# print(f"总共有 {len(all_labels_for_model)} 个细分标签可供模型使用。")
# # print(all_labels_for_model[:5]) # 打印前5个看看

# # 3. 模拟模型识别过程：假设模型处理完一个视频后，返回了相似度最高的文本
# model_output_text = "A person is brushing their teeth."

# # 4. 使用 get_hierarchy 方法，自动查找其层级分类
# hierarchy_info = classifier.get_hierarchy(model_output_text)

# # 5. 打印结果
# print(f"\n模型识别结果: '{model_output_text}'")
# print("对应的层级分类是:")
# print(json.dumps(hierarchy_info, indent=2, ensure_ascii=False))

# # 另一个例子
# model_output_text_2 = "A person is falling down."
# hierarchy_info_2 = classifier.get_hierarchy(model_output_text_2)
# print(f"\n模型识别结果: '{model_output_text_2}'")
# print("对应的层级分类是:")
# print(json.dumps(hierarchy_info_2, indent=2, ensure_ascii=False))

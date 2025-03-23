import os
import re
import requests

class StockSentimentAnalyzer:
    def __init__(self, model_name="deepseek-ai/deepseek-v3", api_key=None):
        self.api_url = "https://api.siliconflow.cn/v1/chat/completions"
        self.model = model_name
        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
        
        if not self.api_key:
            raise ValueError("API key is required. Set via env SILICONFLOW_API_KEY or parameter")
            
        self.prompt_template = """请分析以下中文股票市场评论的情绪强度，给出一个介于[-1, 1]之间的精确到小数点后两位的数值评分。
要求：
1. -1表示极度悲观，0表示中性，1表示极度乐观
2. 只返回数值，不要包含任何其他内容

评论内容：{}

情绪评分："""

    def analyze_sentiment(self, text):
        try:
            # 构造请求数据
            prompt = self.prompt_template.format(text)
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            data = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2
            }

            # 发送API请求
            response = requests.post(self.api_url, headers=headers, json=data)
            response.raise_for_status()  # 检查HTTP错误

            # 解析响应
            result = response.json()
            content = result['choices'][0]['message']['content']

            # 提取数值
            match = re.search(r"[-+]?\d*\.\d+|\d+", content)
            if match:
                score = float(match.group())
                return max(-1.0, min(1.0, score))
            return None

        except requests.exceptions.RequestException as e:
            print(f"API请求失败: {str(e)}")
            return None
        except KeyError as e:
            print(f"响应格式错误: {str(e)}")
            return None
        except Exception as e:
            print(f"未知错误: {str(e)}")
            return None

# 使用示例
if __name__ == "__main__":
    # 需要先设置环境变量 SILICONFLOW_API_KEY 或在此直接传入API密钥
    analyzer = StockSentimentAnalyzer(api_key="sk-qfkaxzzgndoptlvnxjbqqiibdzmwvjfxfnivlgvkzlxzgfoh")

    comments = [
        "茅台股价再创新高，消费板块持续走强！",
        "中美贸易战升级，半导体行业面临重大危机。",
        "今日大盘横盘整理，市场观望情绪浓厚。",
        "上市公司财务造假曝光，投资者损失惨重！",
        "央行降准释放流动性，银行板块有望受益。",
        "芭比Q了",
        "Fuck!"
    ]

    for comment in comments:
        score = analyzer.analyze_sentiment(comment)
        print(f"评论: {comment}")
        print(f"情绪评分: {score}\n")
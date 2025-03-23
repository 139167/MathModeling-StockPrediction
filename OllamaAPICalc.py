import re
from ollama import Client
import pandas as pd

df = pd.read_csv('Comment-同长度.csv')
info = df.values.tolist()

class StockSentimentAnalyzer:
    # Another Model Named: "deepseek-r1:7b" / "qwen:7b" / "deepseek-r1:14b"
    def __init__(self, model_name="qwen:7b"):
        # self.client = Client(host='http://127.0.0.1:11434')
        # self.client = Client(host='http://192.168.3.207:11434')
        self.client = Client(host='http://10.147.20.104:11434')
        self.model = model_name
        self.prompt_template = """请分析以下中文股票市场评论的情绪强度，给出一个介于[-1, 1]之间的精确到小数点后两位的数值评分。
要求：
1. -1表示极度悲观，0表示中性，1表示极度乐观
2. 只返回数值，不要包含任何其他内容
3. 你需要知道一些现代用语言，如“芭比Q了”是负面，而“稳啦”是正面
4. 你需要了解标点符号以及语气词对效果的一些影响
5. 你需要避免极度的情感判断，例如 1.0 和 -1.0 的使用频率应该很低
6. 你需要知道一些股票术语的情绪含义，如“涨停”是正面，而“熔断”是负面

评论内容：{}

情绪评分："""

    def analyze_sentiment(self, text):
        try:
            prompt = self.prompt_template.format(text)
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.1}  # 降低随机性
            )

            # 使用正则表达式提取数值
            match = re.search(r"[-+]?\d*\.\d+|\d+", response['response'])
            if match:
                score = float(match.group())
                return max(-1.0, min(1.0, score))  # 确保数值在[-1, 1]范围内
            else:
                return None
        except Exception as e:
            print(f"API Failure: {str(e)}")
            return None
res = []

# 使用示例
if __name__ == "__main__":
    # print(type(comments))
    analyzer = StockSentimentAnalyzer()

    for infos in info:
        inf = infos[1]
        date = infos[0]
        score = analyzer.analyze_sentiment(inf)
        print(f"评论: {inf}")
        print(f"情绪评分: {score}")
        tmp = [date, score]
        print(tmp)
        print("=====================================")
        res.append(tmp)

    df = pd.DataFrame(res, columns=['Date', 'idx'])
    print(df)
    df.to_csv("./Out.csv")

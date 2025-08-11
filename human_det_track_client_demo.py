import requests

url = "http://localhost:9000/predict/"
# files = [
#     ('image_files', open("bus.jpg", 'rb')),
# ]
# response = requests.post(url, files=files)
# print(response.json())
data = {
    'video_url': '/root/InternVideo/InternVideo2/multi_modality/test_video/test_video.mp4',
    'save_video': 'false'  # FastAPI 表单参数是字符串
}
response = requests.post(url, data=data)
print(response.json())

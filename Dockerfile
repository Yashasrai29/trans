FROM python:3.13.1

WORKDIR /fastapi/trans

COPY requirements.txt requirements.txt

RUN apt-get update && apt-get install git -y

RUN pip install -r requirements.txt

RUN pip install "git+https://github.com/openai/whisper.git"

RUN apt-get update && apt-get install -y ffmpeg

COPY . .

EXPOSE 8000

CMD [ "uvicorn", "index:app", "--host", "0.0.0.0", "--port", "8000" ]
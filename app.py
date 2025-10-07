from strands.models.ollama import OllamaModel
from strands import Agent

from yt_dl_tool import download_youtube_audio
from transcribe_tool import transcribe

ollama_model = OllamaModel(
    model_id="llama3.2", host="http://localhost:11434", temperature=0.0
)

my_agent = Agent(
    name="Coordinator Agent",
    description="An agent that generates AWS certification-style questions from a YouTube video.",
    model=ollama_model,
    tools=[download_youtube_audio, transcribe],
)


my_agent(
    """
    Download the audio from this video: https://www.youtube.com/watch?v=W1zGjrH3BJI&ab_channel=TinyTechnicalTutorials,
    from it's downloaded audio file transcribe it, and create exactly  five AWS certification-style questions based on the transcription.
    Present the answers at the end and include only the questions and answers in the output.

    Notes:
        - First download the audio and then starts the transcription.
        - The path the mp3 file was stored must be passed to transcription as audio_file parameter.
        - Wait for the transcription tool, if it outputs FAILED, output why it failed and dont generate any question.

    I should only start the transcription after the audio file is completed download.
    """
)

# my_agent(
#     """
#     Transcribe the audio from the file 'audio.mp3' in the current directory,
#     and create exactly five AWS certification-style questions based on the transcription.
#     Present the answers at the end and include only the questions and answers in the output.
#
#     Notes:
#         - The path the mp3 file was stored must be passed to transcription as audio_file parameter.
#         - Wait for the transcription tool, if it outputs FAILED, output why it failed and dont generate any question.
#
#     I should only start the transcription after the audio file is completed download.
#     """
# )

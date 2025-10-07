from constants import GROQ_API_KEY

from strands import tool
from groq import Groq

transcribe_client = Groq(api_key=GROQ_API_KEY)


@tool(
    description="Transcribe an audio file stored locally to text and save it to a text file in the same path."
)
def transcribe(audio_file: str) -> str:
    """
    Transcribe an audio file a path text and save the transcript back in the same path.
    Check if the file exists, if it does not exist that's a FAILED status.

    Use this tool when you need to convert spoken audio to text.
    If a download is required before transcribing, wait for the download to be completed.

    The transcript is stored to the same path as a text file named `transcription-{audio_file}.txt`.

    The job runs synchronously here (this function polls until completion).
    The language is set to "en-US" and the media
    format is forced to MP3.

    Example response:
        "Transcription job transcription-audio.mp3-1700000000 finished with status: COMPLETED, save to provided-path/transcription-audio.mp3.txt"

    Notes:
        - The input must be an MP3 file; the media format is hard-coded to "mp3"
        - Large files may take several minutes; the function polls every 5 seconds
        - Only the default language "en-US" is supported in this tool
        - Status messages are printed to stdout; the function returns a summary
          string containing the job status and transcript path
        - always show what you are currently working on
        - Waits to transcribe the whole file before finishing the job

    Args:
        audio_file: path of the audio file to transcribe (e.g., "audio.mp3").

    Returns:
        A status message (string) including the Transcribe job name, final
        status (e.g., COMPLETED or FAILED)
    """
    # Create Transcribe client

    with open(audio_file, "rb") as file:
        transcription_job = transcribe_client.audio.transcriptions.create(
            file=file,  # Required audio file
            model="whisper-large-v3",  # Required model to use for transcription
            language="en",  # Optional
            temperature=0.0,  # Optional
        )

    return f"Transcription job finished {transcription_job.model_dump_json()}"

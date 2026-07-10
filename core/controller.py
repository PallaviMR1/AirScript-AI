from core.pipeline import ProcessingPipeline


class ApplicationController:

    """
    Controls the application.

    Owns only one object:
    ProcessingPipeline
    """

    def __init__(self):

        self.pipeline = ProcessingPipeline()

    def run(self):

        self.pipeline.run()
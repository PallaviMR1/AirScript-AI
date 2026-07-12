from core.pipeline import Pipeline


class ApplicationController:

    """
    Controls the application.

    Owns only one object:
    ProcessingPipeline
    """

    def __init__(self):

        self.pipeline = Pipeline()

    def run(self):

        self.pipeline.run()

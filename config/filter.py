import logging
import logging.config

# Custom filter to trim the last 3 characters from the filename
class FilenameTrimFilter(logging.Filter):
    def filter(self, record):
        # Trim the last three characters of the filename
        if record.filename:
            record.filename_trimmed = record.filename[:-3]
        else:
            record.filename_trimmed = record.filename
        return True

class BelowWarningFilter(logging.Filter):
    def filter(self, record):
        # Allow only messages below WARNING
        return record.levelno < logging.WARNING
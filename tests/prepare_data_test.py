import unittest
import os
import shutil
import tempfile
import zipfile
import io
from unittest.mock import patch, MagicMock

# Adjust the import path if your script is not directly runnable from the tests directory
# This assumes prepare_data.py is in a 'scripts' folder sibling to the 'tests' folder
import sys
# Get the absolute path to the project's root directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
scripts_dir = os.path.join(project_root, 'scripts')
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

try:
    import prepare_data
except ImportError:
    raise ImportError("Failed to import 'prepare_data'. Ensure 'scripts_dir' is correctly added to sys.path and the script exists.")


class TestPrepareData(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory to act as the base output directory
        self.test_dir = tempfile.mkdtemp()
        self.output_dir = os.path.join(self.test_dir, "data", "vqa_rad") # Simulates args.output
        os.makedirs(self.output_dir, exist_ok=True)

        # Create a dummy zip file in memory
        self.zip_buffer = io.BytesIO()
        with zipfile.ZipFile(self.zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            # Add dummy JSON file
            zf.writestr("VQA_RAD Dataset Public.json", '{"info": "dummy VQA-RAD data"}')
            # Add dummy image file in an images folder
            zf.writestr("images/dummy_image.png", b"dummy_image_content")
        self.zip_buffer.seek(0) # Rewind the buffer to the beginning

    def tearDown(self):
        # Remove the temporary directory after the test
        shutil.rmtree(self.test_dir)

    @patch('prepare_data.requests.get')
    @patch('prepare_data.tqdm', lambda x, **kwargs: x) # Mock tqdm to disable progress bar
    def test_prepare_vqa_rad_data_success(self, mock_requests_get):
        # Configure the mock response for requests.get
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {'content-length': str(len(self.zip_buffer.getvalue()))}
        mock_response.iter_content.return_value = [self.zip_buffer.read(8192)] # Simulate chunked reading
        mock_response.raise_for_status.return_value = None # Ensure no HTTPError is raised
        
        # This context manager simulates the 'with requests.get(...) as r:' block
        def mock_get_context_manager(*args, **kwargs):
            mock_response.content = self.zip_buffer.getvalue() # for older requests versions if iter_content not enough
            return mock_response
        
        mock_requests_get.return_value.__enter__ = mock_get_context_manager # for 'with ... as r'
        mock_requests_get.return_value.__exit__ = MagicMock()


        # Call the function to test
        prepare_data.prepare_vqa_rad_data(self.output_dir)

        # Assertions
        # 1. Check if requests.get was called with the correct URL
        mock_requests_get.assert_called_once_with(prepare_data.VQA_RAD_URL, stream=True)

        # 2. Check if the target output files and folders exist
        expected_json_path = os.path.join(self.output_dir, "VQA_RAD Dataset Public.json")
        expected_images_dir = os.path.join(self.output_dir, "images")
        expected_image_file_path = os.path.join(expected_images_dir, "dummy_image.png")

        self.assertTrue(os.path.exists(expected_json_path), "JSON file not found")
        self.assertTrue(os.path.isdir(expected_images_dir), "Images directory not found")
        self.assertTrue(os.path.exists(expected_image_file_path), "Dummy image file not found")

        # 3. Check content of the dummy JSON (optional, but good for sanity)
        with open(expected_json_path, 'r') as f:
            content = f.read()
            self.assertEqual(content, '{"info": "dummy VQA-RAD data"}')
        
        # 4. Check content of the dummy image (optional)
        with open(expected_image_file_path, 'rb') as f:
            content = f.read()
            self.assertEqual(content, b"dummy_image_content")

        # 5. Check if the temporary downloaded zip file was cleaned up.
        # The zip is downloaded to a subfolder of self.output_dir named "temp_download_vqa_rad"
        # and then the zip itself (e.g., 89kps.zip) is removed from there.
        temp_download_subfolder = os.path.join(self.output_dir, "temp_download_vqa_rad")
        
        # The script renames the downloaded file based on resource_id or a generic name
        # For VQA_RAD_URL = "https://files.osf.io/v1/resources/89kps/providers/osfstorage/?zip="
        # the resource_id is "89kps", so the zip file would be "89kps.zip"
        expected_zip_name_in_temp = "89kps.zip" 
        downloaded_zip_path = os.path.join(temp_download_subfolder, expected_zip_name_in_temp)
        self.assertFalse(os.path.exists(downloaded_zip_path), 
                         f"Downloaded zip file {downloaded_zip_path} was not removed.")
        
        # Check if the temp_download_subfolder is empty or removed (if it was different from output_dir)
        # In prepare_vqa_rad_data, temp_download_dir is created inside output_dir.
        # If it's empty after removing the zip, it's removed.
        if os.path.exists(temp_download_subfolder):
             self.assertEqual(len(os.listdir(temp_download_subfolder)), 0, 
                              f"Temporary download folder {temp_download_subfolder} is not empty after cleanup.")


    @patch('prepare_data.requests.get')
    def test_prepare_vqa_rad_data_download_failure(self, mock_requests_get):
        # Simulate a download failure
        mock_requests_get.side_effect = prepare_data.requests.exceptions.RequestException("Test download error")

        # Call the function
        prepare_data.prepare_vqa_rad_data(self.output_dir)

        # Assertions
        mock_requests_get.assert_called_once_with(prepare_data.VQA_RAD_URL, stream=True)
        
        # Check that no data files were created
        expected_json_path = os.path.join(self.output_dir, "VQA_RAD Dataset Public.json")
        self.assertFalse(os.path.exists(expected_json_path), "JSON file should not exist on download failure.")
        
        temp_download_subfolder = os.path.join(self.output_dir, "temp_download_vqa_rad")
        # The script tries to remove the temp_download_dir on failure.
        # Depending on timing, it might exist but be empty, or be removed.
        # A robust check is that the downloaded zip file itself is not there.
        expected_zip_name_in_temp = "89kps.zip" 
        downloaded_zip_path = os.path.join(temp_download_subfolder, expected_zip_name_in_temp)
        self.assertFalse(os.path.exists(downloaded_zip_path), 
                         f"Downloaded zip file {downloaded_zip_path} should not exist on download failure.")


    @patch('prepare_data.requests.get')
    @patch('prepare_data.zipfile.ZipFile')
    @patch('prepare_data.tqdm', lambda x, **kwargs: x)
    def test_prepare_vqa_rad_data_extraction_failure(self, mock_zipfile, mock_requests_get):
        # Configure the mock response for requests.get to succeed
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {'content-length': str(len(self.zip_buffer.getvalue()))}
        mock_response.iter_content.return_value = [self.zip_buffer.read(8192)]
        mock_response.raise_for_status.return_value = None
        def mock_get_context_manager(*args, **kwargs):
            return mock_response
        mock_requests_get.return_value.__enter__ = mock_get_context_manager
        mock_requests_get.return_value.__exit__ = MagicMock()
        
        # Simulate an extraction failure
        mock_zipfile.side_effect = zipfile.BadZipFile("Test extraction error")

        prepare_data.prepare_vqa_rad_data(self.output_dir)

        mock_requests_get.assert_called_once_with(prepare_data.VQA_RAD_URL, stream=True)
        
        # Check that the zip file was attempted to be opened
        # The path to the zip file will be inside the temp_download_vqa_rad subfolder
        temp_download_subfolder = os.path.join(self.output_dir, "temp_download_vqa_rad")
        expected_zip_path = os.path.join(temp_download_subfolder, "89kps.zip")
        mock_zipfile.assert_called_with(expected_zip_path, 'r')
        
        # Check that no data files were created in the final location
        expected_json_path = os.path.join(self.output_dir, "VQA_RAD Dataset Public.json")
        self.assertFalse(os.path.exists(expected_json_path), "JSON file should not exist on extraction failure.")


# This allows running the tests from the command line
if __name__ == '__main__':
    # Adjust sys.path to find the 'scripts' directory if test is run directly
    # This is a more robust way to handle path for direct execution
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root_from_test = os.path.abspath(os.path.join(current_dir, '..'))
    scripts_dir_from_test = os.path.join(project_root_from_test, 'scripts')
    if scripts_dir_from_test not in sys.path:
        sys.path.insert(0, scripts_dir_from_test)
    
    # Re-import with modified path if necessary (though class-level import might already work)
    try:
        import prepare_data 
    except ImportError:
        print("Retrying import of prepare_data after path adjustment for direct script run.")
        # This is usually not needed if the initial sys.path modification at the top level worked.

    unittest.main()
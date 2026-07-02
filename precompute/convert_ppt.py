import os
import win32com.client

def convert_to_pdf():
    ppt_path = os.path.abspath("Mathur_Sahab_Submission.pptx")
    pdf_path = os.path.abspath("Mathur_Sahab_Submission.pdf")
    
    if not os.path.exists(ppt_path):
        print(f"Error: {ppt_path} not found.")
        return
        
    print(f"Opening PowerPoint to convert {ppt_path} to PDF...")
    try:
        powerpoint = win32com.client.Dispatch("PowerPoint.Application")
        # Ensure it works in background without popping up window
        powerpoint.Visible = True # PowerPoint requires Visible=True for some operations on Windows
        
        presentation = powerpoint.Presentations.Open(ppt_path, ReadOnly=True, WithWindow=False)
        print("Saving as PDF...")
        presentation.SaveAs(pdf_path, 32) # 32 is ppSaveAsPDF
        presentation.Close()
        powerpoint.Quit()
        print(f"Successfully converted to PDF: {pdf_path}")
    except Exception as e:
        print(f"Error during PDF conversion: {e}")

if __name__ == "__main__":
    convert_to_pdf()

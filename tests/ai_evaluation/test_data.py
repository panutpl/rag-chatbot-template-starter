TEST_CASES=[
    {
        "question": "What is the difference between crc and checksum?",
    
         "expected_answer": (
             "Checksum uses 1's complement arithmetic to add data "
            "segments and generate a checksum. CRC uses binary "
            "division and a predefined generator polynomial. "
            "CRC generally provides more reliable error detection, "
            "while some error patterns may go undetected by checksum."
         )   
    }
    
]
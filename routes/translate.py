from fastapi import APIRouter
from pydantic import BaseModel
from transformers import MarianMTModel, MarianTokenizer, AutoModelForSeq2SeqLM, AutoTokenizer, NllbTokenizer  
import torch


translate_app = APIRouter()



    
# Load model and tokenizer
model_name = "facebook/nllb-200-distilled-600M"  # or "facebook/nllb-200-1.3B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

tokenizer2 = NllbTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")



# Translation request model
class TranslationRequest(BaseModel):
    text: str 
    source_lang: str
    target_lang: str

def get_model_name(source: str, target: str):
    return f"Helsinki-NLP/opus-mt-{source}-{target}"

@translate_app.post("/translate/")
async def translate_text(request: TranslationRequest):
    try:
        model_name = get_model_name(request.source_lang, request.target_lang)
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)

        inputs = tokenizer(request.text, return_tensors="pt")
        translated = model.generate(**inputs)
        translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)

        return {"translated_text": translated_text}
    except Exception as e:
        return {"error": str(e)}
    
#nllb-200 supports 202 languages - 21-03-2025 T 12:40:00(IST)
@translate_app.get("/translate/")
def translate(text: str, src_lang: str, tgt_lang: str):
    """
    Translate text from source language to target language.
    
    :param text: Text to translate
    :param src_lang: Source language code (e.g., "eng_Latn")
    :param tgt_lang: Target language code (e.g., "fra_Latn")
    :return: Translated text
    """
    inputs = tokenizer(text, return_tensors="pt")
    
    # Set source and target language
    tokenizer.src_lang = src_lang
    with torch.no_grad():
        output_tokens = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lang))
    
    translated_text = tokenizer.batch_decode(output_tokens, skip_special_tokens=True)[0]
    return {"translated_text": translated_text}

@translate_app.get("/languages/")
def get_languages():
    """
    Get all supported language codes in NLLB-200.
    """
    try:
        vocab = tokenizer.vocab.keys()
        language_codes = [token for token in vocab if "_" in token and token.split("_")[0].isalpha()]
        return {"language_codes": list(language_codes)}
    except Exception as e:
        return {"error": str(e)}



from unittest.mock import patch

import numpy as np
import pytest

from iantirta.models import BaseASRModelMixin, Qwen3ASRModel, Wav2Vec2CTCModel
from iantirta.models.asr.base_asr_model import detect_text_language


def lyrics() -> list[str]:
    return ["indo_lyric", "mandarin_lyric"]


class TestASRModel:
    @pytest.fixture(autouse=True)
    def setup_class_model(self):
        self.model = BaseASRModelMixin("unit_test")

        assert self.model.samplerate == 16000
        assert self.model.audio_channels == 1

    @pytest.fixture(autouse=True)
    def setup_class_vars(self, separated_path, setup_class_model):
        wav, sr = self.model.load_audio(audio_path=separated_path)
        assert self.model.samplerate == sr

        *shape, C, T = wav.shape
        assert C == self.model.audio_channels

        self.wav = wav.squeeze()

    @pytest.mark.parametrize("lyric_fname", lyrics())
    def test_prepare_infer_data(self, request, audio_segments, lyric_fname):
        """
        Test againts infer data.
        Using different lyrics works here.
        because this is only preparing data and lyric
        here still doesnt known its correlation with audio segment.
        """
        lyric = request.getfixturevalue(lyric_fname)

        infer_data = self.model.prepare_infer_data(
            wav=self.wav,
            audio_segments=audio_segments,
            references=lyric,
            languages=None,
        )
        field_names = [
            "wavs", "offsets",
            "languages", "references",
        ]
        for name in field_names:
            assert name in infer_data
            outvar = infer_data[name]
            assert isinstance(outvar, list)

            assert len(outvar) == len(audio_segments)

        offsets = infer_data.pop("offsets")

        assert len(offsets) == len(audio_segments)
        assert len(infer_data["wavs"]) == len(audio_segments)

    @pytest.mark.parametrize("lyric_fname", lyrics())
    def test_detect_language(self, request, lyric_fname):
        lyric = request.getfixturevalue(lyric_fname)
        lang = detect_text_language(lyric)
        assert isinstance(lang, str)


class TestQwenASRModel:
    """
    Wrapper class for testing Qwen ASR Model
    """
    @pytest.fixture
    def use_model_qwen(self):
        with patch.object(Qwen3ASRModel, "load_model"):
            self.model = Qwen3ASRModel(
                "unit_test_qwen"
            )
            yield

    @pytest.mark.parametrize("lyric_fname", lyrics())
    def test_qwen_detect_language_iso639_1(self, use_model_qwen, lyric_fname, request):
        """
        Test Qwen model uses ISO 639-1 ``Country Name`` language.
        """
        lyric = request.getfixturevalue(lyric_fname)
        lang = self.model.detect_text_lang(lyric)

        assert isinstance(lang, str)
        assert len(lang) == 2  # 2 letter ISO 639-1 ``Country Name``

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan takut jangan",
             "jangan takut"),
            ("jangan takut " * 102, "jangan takut"),
            ("Jangan Takut, " * 50, "Jangan Takut,"),
            ("apa kabar halo kabar baik", "apa kabar halo kabar baik"),
            ("aku aku", "aku aku"),
            ("aku " * 50, "aku"),
            ("Hallo ada kabar apa, kabar aku baik, bagaimana kabar kamu", "Hallo ada kabar apa, kabar aku baik, bagaimana kabar kamu")
        ]
    )
    def test_qwen_fix_repeat(self, use_model_qwen, text, expected):
        final_text = self.model.fix_word_repetation(text)
        assert final_text == expected

    @pytest.mark.parametrize(
        ("lang", "expected"), [
            ('zh', 'cmn-script_simplified'),
            ('zh-tw', 'cmn-script_simplified'),
            ('zh-cn', 'cmn-script_simplified'),
            ('id', 'ind'),
            ('sw', 'eng'),
            ('no', 'eng'),
            ('ind', 'ind'),
            ('cmn-script_simplified', 'cmn-script_simplified'),
            ('en', 'eng')
        ]
    )
    def test_qwen_mms_force_aligner(self, lang, expected, use_model_qwen):
        with patch.object(self.model.force_aligner, '_align'):
            pass


class TestMMSASRModel:
    """
    Wrapper class for testing MMS Facebook CTC Model
    """
    
    @pytest.fixture
    def use_model_mms(self):
        with patch.object(Wav2Vec2CTCModel, "load_model"):
            self.model = Wav2Vec2CTCModel(
                "unit_test_mms"
            )
            yield

    @pytest.mark.parametrize("lyric_fname", lyrics())
    def test_mms_detect_language_iso639_3(self, use_model_mms, lyric_fname, request):
        """
        MMS Model uses iso639-3 with some exception to some of its script language
        """
        lyric = request.getfixturevalue(lyric_fname)
        lang = self.model.detect_text_lang(lyric)

        assert isinstance(lang, str)
        assert len(lang) >= 3  # 3 letter

    @pytest.mark.parametrize(
        ("lang", "expected"), [
            ('zh', 'cmn-script_simplified'),
            ('zh-tw', 'cmn-script_simplified'),
            ('zh-cn', 'cmn-script_simplified'),
            ('id', 'ind'),
            ('sw', 'eng'),
            ('no', 'eng'),
            ('ind', 'ind'),
            ('cmn-script_simplified', 'cmn-script_simplified'),
            ('en', 'eng')
        ]
    )
    def test_mms_normalization_language(self, use_model_mms, lang, expected):
        """
        Test mms normalization language for its alignment.
        """
        langs = self.model._normalize_languages([lang])
        for new_lang in langs:
            assert new_lang == expected
            assert isinstance(new_lang, str)
            assert len(new_lang) >= 3 # 3 letter

    def test_group_by_language(self, use_model_mms):
        wav1 = np.arange(1000)
        wav2 = np.arange(2000)
        wavs = [wav1, wav2, wav1]
        languages = ["eng", None, "eng"]

        audio_groups = self.model.group_by_language(wavs, languages)
        assert len(audio_groups["eng"]) == 2
        assert len(audio_groups[None]) == 1


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([
        '-v', '-s',
        '--log-cli-level=DEBUG',
        __file__ + '::TestMMSASRModel::test_mms_normalization_language'
    ]))
